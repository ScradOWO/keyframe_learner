//! `manifold storage`: compact resumable checkpoint (KFC1) for the frozen keyframe memory, and a small deterministic
//! experiment on what each stored form costs in bytes and gives in held-out accuracy and reconstruction.
//!
//! KFC1 (little-endian), written only at a task boundary (after sleep, every keyframe frozen): config, seed and RNG
//! state, retention setting, young-keyframe variance, I/P counters, episode reconstruction stats, per-label
//! counts, then per keyframe: label, r, member count, s2, logdet, hashed flag, mu[D], lam[r], u[r][D], and the number
//! of compressed P-frame rows that follow (r floats each). `checkpoint(false)` writes zero rows: the compact form.
//! Rows are an unordered set per keyframe (the memory has no episode ids), so the per-keyframe row count is the only
//! addressing metadata, and it is in the byte counts.
//!
//! `manifold storage [coco] [r=..] [z=..] [q=..] [shrink=..] [keep=tau] [n=..] [seed=..]`

use super::{d2, dot, par_map, Cfg, Kf, Mem, Rec};
use crate::data::Sample;
use crate::model::Rng;
use std::io::{Error, ErrorKind, Result};

const TASKS: usize = 4;

fn bad(m: &str) -> Error {
    Error::new(ErrorKind::InvalidData, format!("KFC1 checkpoint: {m}"))
}

struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: bool) {
        self.0.push(v as u8);
    }
    fn u32(&mut self, v: usize) {
        self.0.extend(u32::try_from(v).expect("count fits in u32").to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend(v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend(v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend(v.to_le_bytes());
    }
}

struct R<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| bad("truncated"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn flag(&mut self) -> Result<bool> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(bad("flag byte is not 0 or 1")),
        }
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    /// n finite floats (bytes are checked before anything is allocated).
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let s = self.take(n.checked_mul(4).ok_or_else(|| bad("size overflow"))?)?;
        let v: Vec<f32> = s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        v.iter().all(|x| x.is_finite()).then_some(v).ok_or_else(|| bad("non-finite float"))
    }
}

impl Mem {
    /// KFC1 checkpoint. `deltas`: also write the compressed P-frame rows this memory still holds (all of them, or the
    /// retained ones under selective retention). Errors mid-task: unfrozen keyframes hold raw members.
    pub fn checkpoint(&self, deltas: bool) -> Result<Vec<u8>> {
        if self.kfs.iter().any(|k| !k.raw.is_empty()) {
            return Err(bad("only at a task boundary (sleep first)"));
        }
        let (c, mut w) = (self.cfg, W(b"KFC1".to_vec()));
        w.u32(c.r);
        w.f32(c.z);
        w.f32(c.q);
        w.u8(c.one);
        w.u8(c.fast);
        w.u8(c.par);
        w.u32(c.short);
        w.f32(c.shrink);
        w.u64(self.seed);
        w.u64(self.rng.state());
        w.u8(self.sparse);
        w.u8(self.retain.is_some());
        w.f32(self.retain.unwrap_or(0.0));
        w.f32(self.s2_young.0);
        w.u64(self.s2_young.1 as u64);
        w.u64(self.iframes as u64);
        w.u64(self.pframes as u64);
        let r = self.rec;
        w.u64(r.n);
        w.u64(r.kept);
        w.f64(r.anchor);
        w.f64(r.delta);
        w.f64(r.sel);
        w.u32(self.per_label.len());
        self.per_label.iter().for_each(|&n| w.u32(n));
        w.u32(self.kfs.first().map_or(0, |k| k.mu.len()));
        w.u32(self.kfs.len());
        for k in &self.kfs {
            w.u32(k.label);
            w.u32(k.u.len());
            w.u32(k.cnt);
            w.f32(k.s2);
            w.f32(k.logdet);
            w.u8(!k.hash.is_empty());
            k.mu.iter().chain(&k.lam).chain(k.u.iter().flatten()).for_each(|&v| w.f32(v));
            // r = 0 rows hold no numbers, so they are not written
            let rows = if deltas && !k.u.is_empty() { k.coef.len() } else { 0 };
            w.u32(rows);
            k.coef[..rows].iter().flatten().for_each(|&v| w.f32(v));
        }
        Ok(w.0)
    }

    /// Rebuild a memory from KFC1 bytes; it predicts and keeps learning exactly as the one that wrote them.
    pub fn from_checkpoint(b: &[u8]) -> Result<Mem> {
        let mut rd = R { b, at: 0 };
        if rd.take(4)? != &b"KFC1"[..] {
            return Err(bad("not a KFC1 file"));
        }
        let cfg = Cfg { r: rd.u32()?, z: rd.f32()?, q: rd.f32()?, one: rd.flag()?, fast: rd.flag()?, par: rd.flag()?, short: rd.u32()?, shrink: rd.f32()? };
        if !(cfg.z.is_finite() && cfg.q.is_finite() && cfg.shrink.is_finite() && cfg.shrink >= 0.0) {
            return Err(bad("bad config"));
        }
        let (seed, rng_state, sparse) = (rd.u64()?, rd.u64()?, rd.flag()?);
        let (has_retain, tau) = (rd.flag()?, rd.f32()?);
        let s2_young = (rd.f32()?, rd.u64()? as usize);
        let (iframes, pframes) = (rd.u64()? as usize, rd.u64()? as usize);
        let rec = Rec { n: rd.u64()?, kept: rd.u64()?, anchor: rd.f64()?, delta: rd.f64()?, sel: rd.f64()? };
        if !tau.is_finite() || !(s2_young.0.is_finite() && s2_young.0 > 0.0) || rec.kept > rec.n {
            return Err(bad("bad retention, young variance or episode stats"));
        }
        let nl = rd.u32()?;
        let per_label: Vec<usize> = (0..nl).map(|_| rd.u32()).collect::<Result<_>>()?;
        let (d, nk) = (rd.u32()?, rd.u32()?);
        let mut m = Mem::new(cfg, seed);
        let mut members = vec![0usize; per_label.len()];
        for _ in 0..nk {
            let (label, r, cnt) = (rd.u32()?, rd.u32()?, rd.u32()?);
            let (s2, logdet, hashed) = (rd.f32()?, rd.f32()?, rd.flag()?);
            if d == 0 || label >= per_label.len() || r > cfg.r || r > d || cnt == 0 || !(s2.is_finite() && s2 > 0.0) || !logdet.is_finite() {
                return Err(bad("keyframe header out of range"));
            }
            let mu = rd.f32s(d)?;
            let lam = rd.f32s(r)?;
            if lam.iter().any(|&l| l <= 0.0) {
                return Err(bad("non-positive variance"));
            }
            let u: Vec<Vec<f32>> = rd.f32s(r * d)?.chunks_exact(d).map(|c| c.to_vec()).collect();
            let rows = rd.u32()?;
            if rows > cnt || (r == 0 && rows > 0) {
                return Err(bad("more coefficient rows than members"));
            }
            let coef: Vec<Vec<f32>> = if rows == 0 { vec![] } else { rd.f32s(rows * r)?.chunks_exact(r).map(|c| c.to_vec()).collect() };
            members[label] += cnt;
            let mut k = Kf { label, mu, u, lam, s2, logdet, raw: vec![], coef, cnt, gate: f32::INFINITY, next_fit: usize::MAX, mu_sq: 0.0, umu: vec![], hash: vec![] };
            k.cache();
            if hashed {
                k.hash = m.fly.expand(&k.mu);
            }
            m.kfs.push(k);
        }
        if rd.at != b.len() {
            return Err(bad("trailing bytes"));
        }
        if members != per_label {
            return Err(bad("keyframe member counts do not add up to the per-label counts"));
        }
        m.rng = Rng::new(rng_state);
        (m.per_label, m.s2_young, m.iframes, m.pframes, m.sparse, m.rec) = (per_label, s2_young, iframes, pframes, sparse, rec);
        m.retain = has_retain.then_some(tau);
        Ok(m)
    }
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i + 1));
    }
}

fn gauss(rng: &mut Rng) -> f32 {
    let (u1, u2) = (1.0 - rng.uniform(), rng.uniform());
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Synthetic classes: two modes each, a mode = random centre + 4-d random linear patch + isotropic noise 0.15.
/// Returns training samples per class (index = label) and held-out samples.
fn synth(d: usize, classes: usize, n_train: usize, n_held: usize, seed: u64) -> (Vec<Vec<Sample>>, Vec<Sample>) {
    let mut rng = Rng::new(seed ^ 0x5717);
    let (mut by_class, mut held) = (vec![], vec![]);
    for c in 0..classes {
        let mut modes: Vec<(Vec<f32>, Vec<Vec<f32>>)> = vec![];
        for _ in 0..2 {
            let mu: Vec<f32> = (0..d).map(|_| gauss(&mut rng)).collect();
            let mut b = vec![];
            for _ in 0..4 {
                b.push((0..d).map(|_| 0.5 * gauss(&mut rng)).collect::<Vec<f32>>());
            }
            modes.push((mu, b));
        }
        let mut v = vec![];
        for i in 0..n_train + n_held {
            let (mu, b) = &modes[rng.below(2)];
            let w: Vec<f32> = (0..4).map(|_| gauss(&mut rng)).collect();
            let mut px = mu.clone();
            for (w, b) in w.iter().zip(b) {
                px.iter_mut().zip(b).for_each(|(x, b)| *x += w * b);
            }
            px.iter_mut().for_each(|x| *x += 0.15 * gauss(&mut rng));
            let s = Sample { px, label: c, group: "synth".into() };
            if i < n_train { v.push(s) } else { held.push(s) }
        }
        by_class.push(v);
    }
    (by_class, held)
}

/// Real cached crops: DINOv2 features of COCO (or KF_FEATS) train_gt boxes, classes 0..12, at most n per class from
/// the train split and n / 4 from the calibration split (held out). Test boxes are never read.
fn coco_crops(n: usize, seed: u64) -> (Vec<Vec<Sample>>, Vec<Sample>) {
    const C: usize = 12;
    let mut by_class: Vec<Vec<Sample>> = (0..C).map(|_| vec![]).collect();
    let mut held = vec![];
    for s in super::coco_read("train_gt") {
        if s.label >= C {
            continue;
        }
        if s.group.parse::<u64>().expect("image id") % 10 == 1 {
            held.push(s);
        } else {
            by_class[s.label].push(s);
        }
    }
    let mut rng = Rng::new(seed ^ 0xC0C0);
    for v in by_class.iter_mut() {
        shuffle(v, &mut rng);
        v.truncate(n);
    }
    shuffle(&mut held, &mut rng);
    let mut per = vec![0; C];
    held.retain(|s| {
        per[s.label] += 1;
        per[s.label] <= (n / 4).max(1) && !by_class[s.label].is_empty()
    });
    (by_class, held)
}

/// Four shuffled tasks over the same samples. `varied`: each task teaches a new quarter of the classes.
/// `repeated`: each task revisits every class with the next quarter of its samples.
fn stream(by_class: &[Vec<Sample>], repeated: bool, seed: u64) -> Vec<Vec<&Sample>> {
    let c = by_class.len();
    (0..TASKS)
        .map(|t| {
            let mut g: Vec<&Sample> = if repeated {
                by_class.iter().flat_map(|v| &v[v.len() * t / TASKS..v.len() * (t + 1) / TASKS]).collect()
            } else {
                by_class[c * t / TASKS..c * (t + 1) / TASKS].iter().flatten().collect()
            };
            shuffle(&mut g, &mut Rng::new(seed ^ 0x57EA ^ ((t as u64) << 32)));
            g
        })
        .collect()
}

fn teach(m: &mut Mem, tasks: &[Vec<&Sample>]) {
    for t in tasks {
        for s in t {
            m.learn(&s.px, s.label);
        }
        m.sleep();
    }
}

/// Relative squared error of reconstructing x as y (None: nothing stored, rebuilt as 0).
fn err(x: &[f32], y: Option<&[f32]>) -> f32 {
    y.map_or(dot(x, x), |y| d2(x, y)) / dot(x, x).max(1e-6)
}

fn mean<T: Copy + Into<f64>>(v: &[T]) -> f64 {
    v.iter().map(|&x| x.into()).sum::<f64>() / v.len().max(1) as f64
}

fn row(name: &str, bytes: usize, resume: &str, acc: f64, held_rec: f64, train_rec: f64) {
    println!("  {name:<36} {bytes:>10} | {resume:<10} | {acc:6.1} | {:6.1} | {:6.1}", 100.0 * held_rec, 100.0 * train_rec);
}

/// Class-balanced exemplars (picked offline from the whole stream, so an optimistic replay buffer) filling `budget`
/// bytes at D f32 + u32 label each, plus a u32 count. 1-NN accuracy; reconstruction = nearest same-label exemplar.
fn exemplar_row(tag: &str, budget: usize, by_class: &[Vec<Sample>], held: &[&Sample], train: &[&Sample], seed: u64) {
    let d = train[0].px.len();
    let per = budget.saturating_sub(4) / (4 * d + 4) / by_class.len();
    let mut rng = Rng::new(seed ^ 0xE8E8);
    let ex: Vec<&Sample> = by_class
        .iter()
        .flat_map(|v| {
            let mut i: Vec<usize> = (0..v.len()).collect();
            shuffle(&mut i, &mut rng);
            i.truncate(per);
            i.into_iter().map(move |j| &v[j])
        })
        .collect();
    let nn = |x: &[f32]| ex.iter().min_by(|a, b| d2(&a.px, x).total_cmp(&d2(&b.px, x))).map_or(usize::MAX, |s| s.label);
    let own = |s: &&Sample| err(&s.px, ex.iter().filter(|e| e.label == s.label).min_by(|a, b| d2(&a.px, &s.px).total_cmp(&d2(&b.px, &s.px))).map(|e| &e.px[..]));
    let acc = 100.0 * mean(&par_map(held, |s| (nn(&s.px) == s.label) as u8));
    row(&format!("exemplars @ {tag} bytes, {per}/class"), 4 + ex.len() * (4 * d + 4), "yes", acc, mean(&par_map(held, own)), mean(&par_map(train, own)));
}

fn report(name: &str, by_class: &[Vec<Sample>], held: &[&Sample], cfg: Cfg, tau: f32, seed: u64) {
    assert!(by_class.iter().enumerate().all(|(c, v)| v.iter().all(|s| s.label == c)), "by_class index must be the label");
    let tasks = stream(by_class, name == "repeated", seed);
    let train: Vec<&Sample> = tasks.iter().flatten().copied().collect();
    let d = train[0].px.len();
    let fresh = |retain: Option<f32>| {
        let mut m = Mem::new(cfg, seed);
        m.retain = retain;
        m
    };
    let (mut full, mut sel, mut half) = (fresh(None), fresh(Some(tau)), fresh(None));
    teach(&mut full, &tasks);
    teach(&mut sel, &tasks);
    teach(&mut half, &tasks[..2]);
    // stop after task 2, keep only the compact checkpoint, resume from it
    let mut resumed = Mem::from_checkpoint(&half.checkpoint(false).expect("task boundary")).expect("own checkpoint");
    teach(&mut resumed, &tasks[2..]);
    let (ck_full, ck_compact, ck_sel) = (full.checkpoint(true).unwrap(), full.checkpoint(false).unwrap(), sel.checkpoint(true).unwrap());
    let compact = Mem::from_checkpoint(&ck_compact).expect("own checkpoint");

    let preds = |m: &Mem| par_map(held, |s| m.predict(&s.px));
    let pf = preds(&full);
    let same = |m: &Mem| preds(m).iter().zip(&pf).filter(|(a, b)| a == b).count();
    let acc = |p: &[usize]| 100.0 * mean(&p.iter().zip(held).map(|(p, s)| (*p == s.label) as u8).collect::<Vec<u8>>());
    let n = full.rec.n.max(1) as f64;
    println!("\n{name} stream: {} train episodes in {TASKS} tasks, {} held out, {} classes, {} keyframes, D {d}", train.len(), held.len(), by_class.len(), full.keyframes());
    println!("  {:<36} {:>10} | {:<10} | held % | held rec err % | train rec err %", "memory form", "bytes", "resumable");
    row("full checkpoint (all P-frame rows)", ck_full.len(), "yes", acc(&pf), full.rebuild_error(held) as f64, full.rec.delta / n);
    row("compact checkpoint (no rows)", ck_compact.len(), "yes", acc(&preds(&compact)), compact.rebuild_error(held) as f64, full.rec.anchor / n);
    let kept = format!("selective tau={tau} (kept {:.1}%)", 100.0 * sel.rec.kept as f64 / sel.rec.n.max(1) as f64);
    row(&kept, ck_sel.len(), "yes", acc(&preds(&sel)), sel.rebuild_error(held) as f64, sel.rec.sel / sel.rec.n.max(1) as f64);
    println!("  {:<36} {:>10} | {:<10} | same floats as compact, scored by scripts/coco_detect.py", "KFM1 export", full.export_bytes().len(), "no");
    // class means + counts (a running mean is resumable)
    let means: Vec<Vec<f32>> = by_class.iter().map(|v| (0..d).map(|i| v.iter().map(|s| s.px[i]).sum::<f32>() / v.len().max(1) as f32).collect()).collect();
    let ncm = |x: &[f32]| (0..means.len()).filter(|&c| !by_class[c].is_empty()).min_by(|&a, &b| d2(&means[a], x).total_cmp(&d2(&means[b], x))).unwrap();
    let mrec = |s: &&Sample| err(&s.px, Some(&means[s.label][..]));
    row("class means + counts", means.len() * (4 * d + 4), "yes", 100.0 * mean(&par_map(held, |s| (ncm(&s.px) == s.label) as u8)), mean(&par_map(held, mrec)), mean(&par_map(&train, mrec)));
    exemplar_row("compact", ck_compact.len(), by_class, held, &train, seed);
    exemplar_row("full", ck_full.len(), by_class, held, &train, seed);
    println!(
        "  checks: resumed-after-task-2 predictions identical {}/{} and final state byte-identical {} | compact reload {}/{} | selective {}/{} | KFM1 identical after dropping rows {}",
        same(&resumed),
        held.len(),
        resumed.checkpoint(false).unwrap() == ck_compact,
        same(&compact),
        held.len(),
        same(&sel),
        held.len(),
        compact.export_bytes() == full.export_bytes()
    );
}

fn admission(by: &[Vec<Sample>], held: &[&Sample], cfg: Cfg, seed: u64) {
    let split = by.len() - 2;
    let first: Vec<_> = by[..split].iter().flat_map(|xs| xs.iter().take(xs.len().div_ceil(2))).collect();
    let fresh: Vec<_> = by[..split].iter().flat_map(|xs| xs.iter().skip(xs.len().div_ceil(2))).collect();
    let novel: Vec<_> = by[split..].iter().flatten().collect();
    for reuse in [false, true] {
        let mut m = Mem::new(cfg, seed);
        let mut rng = Rng::new(seed);
        println!("reuse={reuse} | stage, events, skipped, patches, compact bytes, held macro accuracy (old / new), worst old class");
        for (stage, mut events) in [("first", first.clone()), ("exact repeats", first.clone()), ("fresh old-class crops", fresh.clone()), ("two new classes", novel.clone())] {
            shuffle(&mut events, &mut rng);
            let mut skipped = 0;
            for s in &events {
                if reuse {
                    skipped += usize::from(!m.learn_unless_covered(&s.px, s.label));
                } else {
                    m.learn(&s.px, s.label);
                }
            }
            m.sleep();
            m.drop_deltas();
            let mut counts = vec![(0usize, 0usize); by.len()];
            for s in held {
                counts[s.label].0 += usize::from(m.predict(&s.px) == s.label);
                counts[s.label].1 += 1;
            }
            let rates = |group: &[(usize, usize)]| group.iter().filter(|c| c.1 != 0).map(|c| 100.0 * c.0 as f64 / c.1 as f64).collect::<Vec<_>>();
            let old = rates(&counts[..split]);
            let new = rates(&counts[split..]);
            println!("{stage:<21} {:5} {:5} {:5} {:10} {:6.2} {:6.2} {:6.2}", events.len(), skipped, m.keyframes(), m.checkpoint(false).unwrap().len(), mean(&old), mean(&new), old.into_iter().fold(100.0, f64::min));
        }
    }
}

pub fn main(args: &[String]) {
    let kv = |k: &str, d: f32| args.iter().find_map(|a| a.strip_prefix(&format!("{k}="))).map_or(d, |v| v.parse().expect("bad number"));
    let coco = args.iter().any(|a| a == "coco");
    let seed = kv("seed", 1.0) as u64;
    let tau = kv("keep", 0.5);
    let cfg = Cfg { r: kv("r", if coco { 16.0 } else { 8.0 }) as usize, z: kv("z", 3.0), q: kv("q", 4.0), one: args.iter().any(|a| a == "one"), fast: true, par: false, short: 0, shrink: kv("shrink", 300.0) };
    let (by_class, held) = if coco { coco_crops(kv("n", 200.0) as usize, seed) } else { synth(64, 12, kv("n", 400.0) as usize, 100, seed) };
    let held: Vec<&Sample> = held.iter().collect();
    if args.iter().any(|a| a == "classes") {
        let mut m = Mem::new(cfg, seed);
        let mut previous = m.checkpoint(false).expect("empty boundary").len();
        println!("class  rows  fit+sleep ms  keyframes  added bytes  compact bytes  seen accuracy %");
        for (label, xs) in by_class.iter().enumerate().filter(|(_, xs)| !xs.is_empty()) {
            let start = std::time::Instant::now();
            for s in xs {
                m.learn(&s.px, s.label);
            }
            m.sleep();
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            m.drop_deltas();
            let size = m.checkpoint(false).expect("class boundary").len();
            let seen: Vec<_> = held.iter().filter(|s| s.label <= label).collect();
            let correct = seen.iter().filter(|s| m.predict(&s.px) == s.label).count();
            println!("{label:5} {:5} {elapsed:13.1} {:10} {:12} {size:14} {:16.2}", xs.len(), m.keyframes(), size as i64 - previous as i64, 100.0 * correct as f64 / seen.len().max(1) as f64);
            previous = size;
        }
        return;
    }
    if args.iter().any(|a| a == "admission") {
        return admission(&by_class, &held, cfg, seed);
    }
    println!("storage experiment, {} | {cfg:?} | seed {seed}", if coco { "cached COCO crops (train_gt classes 0-11, held out = calibration split)" } else { "synthetic 64-d, 12 classes" });
    println!("rec err = mean |x - rebuilt|^2 / |x|^2. held: projection on the best own-label patch (memory), own-class mean, nearest own-class exemplar.");
    println!("train: each training episode rebuilt from what is stored (memory: its keyframe's anchor + kept coefficients, anchor if dropped).");
    for name in ["varied", "repeated"] {
        report(name, &by_class, &held, cfg, tau, seed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> (Vec<Vec<Sample>>, Vec<Sample>) {
        synth(16, 4, 120, 20, 9)
    }
    fn cfg() -> Cfg {
        Cfg { r: 4, z: 3.0, q: 4.0, one: false, fast: true, par: false, short: 0, shrink: 300.0 }
    }

    #[test]
    fn reuse_skips_familiar_but_accepts_drift_and_new_label() {
        let mut m = Mem::new(cfg(), 1);
        let x = vec![1.0; 16];
        for _ in 0..60 {
            m.learn(&x, 0);
        }
        m.sleep();
        let ck = m.checkpoint(false).unwrap();
        let mut restored = Mem::from_checkpoint(&ck).unwrap();
        assert!(!restored.learn_unless_covered(&x, 0));
        assert_eq!(restored.checkpoint(false).unwrap(), ck);
        assert!(restored.learn_unless_covered(&vec![-1.0; 16], 0));
        assert!(restored.learn_unless_covered(&x, 1));
    }

    #[test]
    fn compact_resume_matches_uninterrupted() {
        let (by, held) = small();
        for repeated in [false, true] {
            let tasks = stream(&by, repeated, 1);
            let mut full = Mem::new(cfg(), 1);
            teach(&mut full, &tasks);
            let mut half = Mem::new(cfg(), 1);
            teach(&mut half, &tasks[..2]);
            let ck = half.checkpoint(false).unwrap();
            assert_eq!(Mem::from_checkpoint(&ck).unwrap().checkpoint(false).unwrap(), ck, "round trip");
            assert_eq!(Mem::from_checkpoint(&ck).unwrap().rng.next(), half.rng.next(), "RNG state");
            let mut half = Mem::new(cfg(), 1);
            teach(&mut half, &tasks[..2]);
            let mut resumed = Mem::from_checkpoint(&half.checkpoint(false).unwrap()).unwrap();
            teach(&mut resumed, &tasks[2..]);
            assert_eq!((resumed.iframes, resumed.pframes, resumed.rng.state()), (full.iframes, full.pframes, full.rng.state()));
            assert_eq!(resumed.checkpoint(false).unwrap(), full.checkpoint(false).unwrap(), "same state after resume");
            assert!(held.iter().all(|s| resumed.predict(&s.px) == full.predict(&s.px)));
        }
    }

    #[test]
    fn dropping_deltas_keeps_scores_export_and_learning() {
        let (by, held) = small();
        let tasks = stream(&by, true, 2);
        let mut a = Mem::new(cfg(), 2);
        teach(&mut a, &tasks[..2]);
        let ck = a.checkpoint(true).unwrap();
        let mut b = Mem::from_checkpoint(&ck).unwrap();
        assert_eq!(b.checkpoint(true).unwrap(), ck, "full round trip");
        b.drop_deltas();
        assert!(b.checkpoint(true).unwrap().len() < ck.len());
        assert_eq!(b.export_bytes(), a.export_bytes(), "KFM1 export unchanged");
        assert!(held.iter().all(|s| a.best_where(&s.px, |_| true) == b.best_where(&s.px, |_| true)), "bits unchanged");
        teach(&mut a, &tasks[2..]);
        teach(&mut b, &tasks[2..]);
        assert_eq!(a.checkpoint(false).unwrap(), b.checkpoint(false).unwrap(), "later learning unchanged");
    }

    #[test]
    fn selective_retention_changes_only_stored_rows() {
        let (by, held) = small();
        let tasks = stream(&by, false, 3);
        let run = |retain| {
            let mut m = Mem::new(cfg(), 3);
            m.retain = retain;
            teach(&mut m, &tasks);
            m
        };
        let (full, sel, none) = (run(None), run(Some(0.5)), run(Some(2.0)));
        let n: usize = tasks.iter().map(|t| t.len()).sum();
        assert_eq!(full.rec.n as usize, n);
        assert_eq!((full.rec.kept as usize, full.rec.sel), (n, full.rec.delta));
        for m in [&sel, &none] {
            assert_eq!(m.export_bytes(), full.export_bytes(), "same keyframes");
            assert!(held.iter().all(|s| m.predict(&s.px) == full.predict(&s.px)));
            assert_eq!((m.rec.n, m.rec.anchor, m.rec.delta), (full.rec.n, full.rec.anchor, full.rec.delta));
            assert!(m.rec.delta <= m.rec.sel + 1e-9 && m.rec.sel <= m.rec.anchor + 1e-9);
            assert_eq!(m.kfs.iter().map(|k| k.coef.len()).sum::<usize>() as u64, m.rec.kept);
        }
        assert!(none.rec.kept <= sel.rec.kept && sel.rec.kept <= full.rec.kept);
        assert!((none.rec.sel - none.rec.anchor).abs() < 1e-9 * none.rec.anchor.max(1.0), "nothing kept falls back to anchors");
        let bytes = |m: &Mem| m.checkpoint(true).unwrap().len();
        assert!(bytes(&none) <= bytes(&sel) && bytes(&sel) <= bytes(&full) && bytes(&none) < bytes(&full));
        let back = Mem::from_checkpoint(&sel.checkpoint(true).unwrap()).unwrap();
        assert_eq!((back.retain, back.rec), (sel.retain, sel.rec));
    }

    #[test]
    fn checkpoint_validation() {
        let (by, _) = small();
        let tasks = stream(&by, false, 4);
        let mut m = Mem::new(cfg(), 4);
        teach(&mut m, &tasks[..1]);
        let ck = m.checkpoint(true).unwrap();
        assert!(Mem::from_checkpoint(&ck[..ck.len() - 1]).is_err(), "truncated");
        assert!(Mem::from_checkpoint(&[&ck[..], &[0u8][..]].concat()).is_err(), "trailing");
        assert!(Mem::from_checkpoint(&[&b"KFM1"[..], &ck[4..]].concat()).is_err(), "magic");
        m.per_label[0] += 1;
        assert!(Mem::from_checkpoint(&m.checkpoint(true).unwrap()).is_err(), "counts");
        m.per_label[0] -= 1;
        m.kfs[0].s2 = -1.0;
        assert!(Mem::from_checkpoint(&m.checkpoint(true).unwrap()).is_err(), "variance");
        m.kfs[0].s2 = f32::NAN;
        assert!(Mem::from_checkpoint(&m.checkpoint(true).unwrap()).is_err(), "nan");
        let s = &tasks[1][0];
        m.learn(&s.px, s.label);
        assert!(m.checkpoint(false).is_err(), "mid-task");
    }
}
