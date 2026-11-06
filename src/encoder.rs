//! Learned encoder (GPU): small CNN -> 128-d unit vector, trained with supervised contrastive loss
//! (SupCon, Khosla et al. 2020) on augmented views. Augmentations mimic what changes between fonts
//! (shift, scale, rotation, stroke weight) or speakers (tempo, pitch, masking).

use crate::data::Sample;
use crate::model::Rng;
use candle_core::{D, DType, Device, Module, Result, Tensor};
use candle_nn::{AdamW, Conv2d, Conv2dConfig, Linear, Optimizer, ParamsAdamW, VarBuilder, VarMap, conv2d, linear};

pub const EMBED: usize = 128;
const BATCH: usize = 128; // distinct samples per step; 2 views each
const STEPS: usize = 1500;
const TAU: f64 = 0.1;
const NAMED_BATCH: usize = 64; // named samples per modality per step (few-names SupCon term)

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Image,
    Audio, // rows = time frames, cols = mel bands
}

pub struct Encoder {
    c1: Conv2d,
    c2: Conv2d,
    c3: Conv2d,
    fc: Linear,
    head: Option<(Linear, Linear)>, // projection head: loss only, dropped for embeddings (SimCLR recipe)
    h: usize,
    w: usize,
    dev: Device,
}

impl Encoder {
    fn new(vb: VarBuilder, h: usize, w: usize, head: bool, dev: &Device) -> Result<Self> {
        let pad = Conv2dConfig { padding: 1, ..Default::default() };
        Ok(Encoder {
            c1: conv2d(1, 32, 3, pad, vb.pp("c1"))?,
            c2: conv2d(32, 64, 3, pad, vb.pp("c2"))?,
            c3: conv2d(64, 128, 3, pad, vb.pp("c3"))?,
            fc: linear(128, EMBED, vb.pp("fc"))?,
            head: if head { Some((linear(EMBED, EMBED, vb.pp("h1"))?, linear(EMBED, EMBED, vb.pp("h2"))?)) } else { None },
            h,
            w,
            dev: dev.clone(),
        })
    }

    /// (N, h*w) -> (N, EMBED), unit length.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let x = x.reshape((n, 1, self.h, self.w))?;
        let x = self.c1.forward(&x)?.relu()?.max_pool2d(2)?;
        let x = self.c2.forward(&x)?.relu()?.max_pool2d(2)?;
        let x = self.c3.forward(&x)?.relu()?.mean(D::Minus1)?.mean(D::Minus1)?;
        unit(&self.fc.forward(&x)?)
    }

    /// What the loss sees: the embedding, or the projection head's output on it.
    fn forward_loss(&self, x: &Tensor) -> Result<Tensor> {
        let z = self.forward(x)?;
        match &self.head {
            Some((a, b)) => unit(&b.forward(&a.forward(&z)?.relu()?)?),
            None => Ok(z),
        }
    }

    /// Embed every sample (no augmentation), in batches.
    pub fn embed(&self, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(xs.len());
        for chunk in xs.chunks(1024) {
            let flat: Vec<f32> = chunk.iter().flat_map(|x| x.iter().copied()).collect();
            let t = Tensor::from_vec(flat, (chunk.len(), self.h * self.w), &self.dev)?;
            out.extend(self.forward(&t)?.detach().to_vec2::<f32>()?);
        }
        Ok(out)
    }
}

fn unit(z: &Tensor) -> Result<Tensor> {
    z.broadcast_div(&z.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-6, f64::MAX)?)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Objective {
    /// Positives = every view with the same teacher label.
    SupCon,
    /// Self-supervised (SimCLR / NT-Xent): positive = the other view of the same sample. Labels unused.
    SimClr,
}

/// SupCon: for each view, pull every other view with the same label, push the rest.
fn supcon(z: &Tensor, labels: &[usize], dev: &Device) -> Result<Tensor> {
    let n = labels.len();
    let sim = (z.matmul(&z.t()?)? / TAU)?;
    let mut self_mask = vec![0f32; n * n];
    let mut pos = vec![0f32; n * n];
    for i in 0..n {
        self_mask[i * n + i] = 1e9;
        for j in 0..n {
            if i != j && labels[i] == labels[j] {
                pos[i * n + j] = 1.0;
            }
        }
    }
    let sim = sim.sub(&Tensor::from_vec(self_mask, (n, n), dev)?)?;
    let logp = candle_nn::ops::log_softmax(&sim, 1)?;
    let pos = Tensor::from_vec(pos, (n, n), dev)?;
    let per = (logp.mul(&pos)?.sum(1)? / pos.sum(1)?.clamp(1.0, f64::MAX)?)?;
    per.mean_all()?.neg()
}

fn bilinear(x: &[f32], h: usize, w: usize, y: f32, xx: f32) -> f32 {
    let (y0, x0) = (y.floor(), xx.floor());
    let (fy, fx) = (y - y0, xx - x0);
    let at = |r: f32, c: f32| -> f32 {
        if r < 0.0 || c < 0.0 || r >= h as f32 || c >= w as f32 { 0.0 } else { x[r as usize * w + c as usize] }
    };
    at(y0, x0) * (1.0 - fy) * (1.0 - fx) + at(y0, x0 + 1.0) * (1.0 - fy) * fx + at(y0 + 1.0, x0) * fy * (1.0 - fx) + at(y0 + 1.0, x0 + 1.0) * fy * fx
}

fn morph(x: &[f32], h: usize, w: usize, dilate: bool) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    for r in 0..h {
        for c in 0..w {
            let mut v = if dilate { 0f32 } else { 1f32 };
            for dr in -1i32..=1 {
                for dc in -1i32..=1 {
                    let (rr, cc) = (r as i32 + dr, c as i32 + dc);
                    let s = if rr < 0 || cc < 0 || rr >= h as i32 || cc >= w as i32 { 0.0 } else { x[rr as usize * w + cc as usize] };
                    v = if dilate { v.max(s) } else { v.min(s) };
                }
            }
            out[r * w + c] = v;
        }
    }
    out
}

/// One random view. Inverse affine sampling about the center, then modality-specific extras.
pub fn augment(x: &[f32], h: usize, w: usize, kind: Kind, r: &mut Rng) -> Vec<f32> {
    let u = |r: &mut Rng, a: f32, b: f32| a + (b - a) * r.uniform();
    let (cy, cx) = ((h as f32 - 1.0) / 2.0, (w as f32 - 1.0) / 2.0);
    let (sy, sx, rot, ty, tx) = match kind {
        Kind::Image => {
            let s = u(r, 0.85, 1.15);
            (s, s * u(r, 0.9, 1.1), u(r, -0.21, 0.21), u(r, -2.0, 2.0), u(r, -2.0, 2.0))
        }
        // tempo (rows), pitch shift (cols), no rotation
        Kind::Audio => (u(r, 0.8, 1.2), 1.0, 0.0, u(r, -2.0, 2.0), u(r, -1.5, 1.5)),
    };
    let (cs, sn) = (rot.cos(), rot.sin());
    let mut out = vec![0f32; h * w];
    for oy in 0..h {
        for ox in 0..w {
            let (dy, dx) = (oy as f32 - cy - ty, ox as f32 - cx - tx);
            let (ry, rx) = (cs * dy + sn * dx, -sn * dy + cs * dx);
            out[oy * w + ox] = bilinear(x, h, w, ry / sy + cy, rx / sx + cx);
        }
    }
    match kind {
        Kind::Image => {
            let p = r.uniform();
            if p < 0.25 {
                out = morph(&out, h, w, true);
            } else if p < 0.5 {
                out = morph(&out, h, w, false);
            }
        }
        Kind::Audio => {
            let gain = u(r, -0.1, 0.1);
            for v in out.iter_mut() {
                *v = (*v + gain).clamp(0.0, 1.0);
            }
            if r.uniform() < 0.5 {
                let (t0, f0) = (r.below(h), r.below(w));
                let (tw, fw) = (1 + r.below(3), 1 + r.below(3));
                for row in 0..h {
                    for col in 0..w {
                        if (row >= t0 && row < t0 + tw) || (col >= f0 && col < f0 + fw) {
                            out[row * w + col] = 0.0;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Train an encoder on `train`. Labels pick positive pairs for SupCon and are ignored by SimClr.
/// Returns it and the final loss.
pub fn train(train: &[&Sample], h: usize, w: usize, kind: Kind, obj: Objective, head: bool, seed: u64) -> Result<(Encoder, f32)> {
    let dev = Device::cuda_if_available(0)?;
    // Seed before the VarMap creates (and randomly initializes) the weights, so runs reproduce.
    dev.set_seed(seed)?;
    let vm = VarMap::new();
    let enc = Encoder::new(VarBuilder::from_varmap(&vm, DType::F32, &dev), h, w, head, &dev)?;
    let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 1e-3, weight_decay: 1e-4, ..Default::default() })?;
    let mut r = Rng::new(seed ^ 0xE1C0DE);
    let mut last = f32::NAN;
    for step in 0..STEPS {
        let (mut flat, mut labels) = (Vec::with_capacity(2 * BATCH * h * w), Vec::with_capacity(2 * BATCH));
        for b in 0..BATCH {
            let s = train[r.below(train.len())];
            for _ in 0..2 {
                flat.extend(augment(&s.px, h, w, kind, &mut r));
                labels.push(match obj {
                    Objective::SupCon => s.label,
                    Objective::SimClr => b, // shortcut: a sample drawn twice in one batch counts as a negative of itself; rare at 128/2600
                });
            }
        }
        let x = Tensor::from_vec(flat, (2 * BATCH, h * w), &dev)?;
        let loss = supcon(&enc.forward_loss(&x)?, &labels, &dev)?;
        opt.backward_step(&loss)?;
        if step + 1 == STEPS || step % 500 == 0 {
            last = loss.to_scalar::<f32>()?;
        }
    }
    Ok((enc, last))
}

/// Symmetric cross-modal InfoNCE (CLIP): row i of `zi` must pick row i of `za` among all of `za`, and vice versa.
fn clip_loss(zi: &Tensor, za: &Tensor, dev: &Device) -> Result<Tensor> {
    let n = zi.dim(0)?;
    let logits = (zi.matmul(&za.t()?)? / TAU)?;
    let eye = Tensor::eye(n, DType::F32, dev)?;
    let diag = |lp: Tensor| -> Result<Tensor> { lp.mul(&eye)?.sum_all()? / n as f64 };
    let rows = diag(candle_nn::ops::log_softmax(&logits, 1)?)?;
    let cols = diag(candle_nn::ops::log_softmax(&logits, 0)?)?;
    (rows + cols)? / -2.0
}

/// Co-occurrence learning: the world shows a picture and a sound of the same symbol together; the learner
/// never sees which symbol. `img`/`aud` are the samples it may meet; labels are used only by the world to
/// build each co-occurring pair, never by the co-occurrence loss. Augmented views on both sides.
/// `named_img`/`named_aud`: the few samples whose names the learner was told; if non-empty, a SupCon term on
/// them (weight 1, NAMED_BATCH per modality per step) is added. Returns (image, audio) encoders.
pub fn train_cooccurrence(img: &[&Sample], aud: &[&Sample], named_img: &[&Sample], named_aud: &[&Sample], seed: u64) -> Result<(Encoder, Encoder, f32)> {
    use crate::{audio, data};
    use std::collections::HashMap;
    let dev = Device::cuda_if_available(0)?;
    dev.set_seed(seed)?;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    let ie = Encoder::new(vb.pp("img"), data::SIDE, data::SIDE, false, &dev)?;
    let ae = Encoder::new(vb.pp("aud"), audio::FRAMES, audio::MELS, false, &dev)?;
    let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 1e-3, weight_decay: 1e-4, ..Default::default() })?;
    let by_label = |v: &[&Sample]| -> HashMap<usize, Vec<usize>> {
        let mut m: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, s) in v.iter().enumerate() {
            m.entry(s.label).or_default().push(i);
        }
        m
    };
    let (il, al) = (by_label(img), by_label(aud));
    let mut symbols: Vec<usize> = il.keys().filter(|k| al.contains_key(k)).copied().collect();
    symbols.sort(); // HashMap order is random per process
    let mut r = Rng::new(seed ^ 0xC0_0CC);
    let mut last = f32::NAN;
    for step in 0..STEPS {
        let (mut fi, mut fa) = (Vec::new(), Vec::new());
        for _ in 0..BATCH {
            let c = symbols[r.below(symbols.len())];
            let (si, sa) = (img[il[&c][r.below(il[&c].len())]], aud[al[&c][r.below(al[&c].len())]]);
            fi.extend(augment(&si.px, ie.h, ie.w, Kind::Image, &mut r));
            fa.extend(augment(&sa.px, ae.h, ae.w, Kind::Audio, &mut r));
        }
        let xi = Tensor::from_vec(fi, (BATCH, ie.h * ie.w), &dev)?;
        let xa = Tensor::from_vec(fa, (BATCH, ae.h * ae.w), &dev)?;
        let mut loss = clip_loss(&ie.forward(&xi)?, &ae.forward(&xa)?, &dev)?;
        for (named, enc, kind) in [(named_img, &ie, Kind::Image), (named_aud, &ae, Kind::Audio)] {
            if named.is_empty() {
                continue;
            }
            let (mut flat, mut labels) = (Vec::new(), Vec::new());
            for _ in 0..NAMED_BATCH {
                let s = named[r.below(named.len())];
                for _ in 0..2 {
                    flat.extend(augment(&s.px, enc.h, enc.w, kind, &mut r));
                    labels.push(s.label);
                }
            }
            let x = Tensor::from_vec(flat, (2 * NAMED_BATCH, enc.h * enc.w), &dev)?;
            loss = (loss + supcon(&enc.forward(&x)?, &labels, &dev)?)?;
        }
        opt.backward_step(&loss)?;
        if step + 1 == STEPS || step % 500 == 0 {
            last = loss.to_scalar::<f32>()?;
        }
    }
    Ok((ie, ae, last))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn augment_keeps_shape_and_range_and_identity_is_close() {
        let mut r = Rng::new(1);
        let x: Vec<f32> = (0..28 * 28).map(|i| ((i % 7) as f32) / 7.0).collect();
        for kind in [Kind::Image, Kind::Audio] {
            let y = augment(&x, 28, 28, kind, &mut r);
            assert_eq!(y.len(), x.len());
            assert!(y.iter().all(|v| (0.0..=1.0).contains(v)));
        }
        // bilinear at integer coordinates returns the pixel itself
        assert_eq!(bilinear(&x, 28, 28, 3.0, 5.0), x[3 * 28 + 5]);
    }

    #[test]
    fn clip_lower_when_pairs_align() {
        let dev = Device::Cpu;
        let zi = Tensor::new(&[[1f32, 0.0], [0.0, 1.0]], &dev).unwrap();
        let good = Tensor::new(&[[1f32, 0.0], [0.0, 1.0]], &dev).unwrap();
        let bad = Tensor::new(&[[0f32, 1.0], [1.0, 0.0]], &dev).unwrap();
        let g = clip_loss(&zi, &good, &dev).unwrap().to_scalar::<f32>().unwrap();
        let b = clip_loss(&zi, &bad, &dev).unwrap().to_scalar::<f32>().unwrap();
        assert!(g < b && g > 0.0, "aligned {g} should beat swapped {b}");
    }

    #[test]
    fn supcon_lower_when_same_labels_align() {
        let dev = Device::Cpu;
        let good = Tensor::new(&[[1f32, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], &dev).unwrap();
        let bad = Tensor::new(&[[1f32, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], &dev).unwrap();
        let l = [0, 0, 1, 1];
        let (g, b) = (supcon(&good, &l, &dev).unwrap().to_scalar::<f32>().unwrap(), supcon(&bad, &l, &dev).unwrap().to_scalar::<f32>().unwrap());
        assert!(g < b, "aligned {g} should beat misaligned {b}");
    }
}
