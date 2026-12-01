//! Keyframe model: fly-style sparse expansion + codec-style keyframe memory.
//!
//! - Expand: fixed random sparse projection to D units, keep top-k (fruit fly mushroom body).
//! - Keyframe: a concept prototype, stored as per-unit firing probabilities.
//! - Learning an input = encoding it against the nearest keyframe:
//!     close + right label -> P-frame: nudge that keyframe toward the input.
//!     far or wrong label  -> I-frame: spawn a new keyframe (grow on surprise / teacher correction).
//! - Bits: total description length = model bits (storing keyframes) + data bits (coding every
//!   replayed input against its nearest keyframe, plus a label correction when that keyframe is wrong).
//! - Sleep: merge, re-fit and drop keyframes; kept only if total bits fall (MDL), else rolled back.

const P_MIN: f32 = 1e-3;
const P_MAX: f32 = 1.0 - 1e-3;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub(crate) fn state(&self) -> u64 {
        self.0
    }
    /// SplitMix64.
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub d: usize,            // expansion units
    pub k: usize,            // active units per input
    pub fan: usize,          // inputs sampled per expansion unit
    pub vigilance: f32,      // min cosine to count as "same concept"
    pub prior_strength: f32, // pseudo-inputs of base-rate prior in every keyframe's coding probabilities
    pub q_bits: f32,         // storage: each unit with p >= 1/64 costs log2(D) + q_bits. Sleep's lambda.
    pub error_bits: f32,     // bits charged per wrong label in replay; 0 = log2(#labels), the plain MDL cost
}

impl Default for Config {
    fn default() -> Self {
        Config { d: 8192, k: 256, fan: 12, vigilance: 0.65, prior_strength: 1.0, q_bits: 12.0, error_bits: 0.0 } // tuned on val (2-round sweep)
    }
}

#[derive(Clone)]
struct Keyframe {
    p: Vec<f32>, // firing probability per unit
    norm: f32,
    base: f32,   // sum over all units of -log2(1-p): data bits if nothing fired
    w: Vec<f32>, // per unit: extra bits when it fires, log2(1-p) - log2(p)
    label: usize,
    n: u32,        // inputs absorbed
    strength: f32, // prior pseudo-inputs (Config::prior_strength)
}

impl Keyframe {
    fn from(h: &[u32], d: usize, label: usize, strength: f32) -> Self {
        let mut p = vec![0f32; d];
        for &i in h {
            p[i as usize] = 1.0;
        }
        let mut f = Keyframe { p, norm: 0.0, base: 0.0, w: Vec::new(), label, n: 1, strength };
        f.refresh();
        f
    }
    /// Coding probabilities: the mean p smoothed toward the base rate by `strength` pseudo-inputs,
    /// so a keyframe built from one example is humble, not certain. Effective n caps at 50 because
    /// online updates use a 0.02 learning-rate floor.
    fn coding_p(&self) -> impl Iterator<Item = f32> + '_ {
        let prior = self.p.iter().sum::<f32>() / self.p.len() as f32; // = k/D: every input has exactly k units on
        let (n, s) = ((self.n as f32).min(50.0), self.strength);
        self.p.iter().map(move |&p| ((n * p + s * prior) / (n + s)).clamp(P_MIN, P_MAX))
    }
    fn refresh(&mut self) {
        self.norm = self.p.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let q: Vec<f32> = self.coding_p().collect();
        self.base = q.iter().map(|&q| -(1.0 - q).log2()).sum();
        self.w = q.iter().map(|&q| (1.0 - q).log2() - q.log2()).collect();
    }
    /// Bernoulli code length of h under this keyframe, in O(k): base + per-active-unit correction.
    fn data_bits(&self, h: &[u32]) -> f32 {
        self.base + h.iter().map(|&i| self.w[i as usize]).sum::<f32>()
    }
    fn model_bits(&self, q_bits: f32) -> f32 {
        let d = self.p.len() as f32;
        self.p.iter().filter(|&&p| p >= 1.0 / 64.0).count() as f32 * (d.log2() + q_bits)
    }
    fn merged(a: &Keyframe, b: &Keyframe) -> Keyframe {
        let (wa, wb) = (a.n as f32, b.n as f32);
        let p = a.p.iter().zip(&b.p).map(|(x, y)| (x * wa + y * wb) / (wa + wb)).collect();
        let mut f = Keyframe { p, norm: 0.0, base: 0.0, w: Vec::new(), label: a.label, n: a.n + b.n, strength: a.strength };
        f.refresh();
        f
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Bits {
    pub model: f32,
    pub data: f32,
}

impl Bits {
    pub fn total(&self) -> f32 {
        self.model + self.data
    }
}

pub struct SleepReport {
    pub before: Bits,
    pub after: Bits,
    pub merges: usize,
    pub dropped: usize,
    pub frames_before: usize,
    pub accepted: bool,
}

pub struct Model {
    pub cfg: Config,
    conn: Vec<u16>,
    frames: Vec<Keyframe>,
    // shortcut: replay keeps every sparse code ever seen (~1 KB each); cap or subsample past ~1M inputs.
    replay: Vec<(Vec<u32>, usize)>,
    n_labels: usize,
    pub iframes: usize,
    pub pframes: usize,
}

impl Model {
    pub fn new(cfg: Config, inputs: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let conn = (0..cfg.d * cfg.fan).map(|_| rng.below(inputs) as u16).collect();
        Model { cfg, conn, frames: Vec::new(), replay: Vec::new(), n_labels: 0, iframes: 0, pframes: 0 }
    }

    pub fn keyframes(&self) -> usize {
        self.frames.len()
    }

    /// Sorted indices of the k most active expansion units.
    pub fn expand(&self, x: &[f32]) -> Vec<u32> {
        let fan = self.cfg.fan;
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let mut act: Vec<(f32, u32)> = self
            .conn
            .chunks(fan)
            .enumerate()
            .map(|(i, c)| (c.iter().map(|&p| x[p as usize]).sum::<f32>() - mean * fan as f32, i as u32))
            .collect();
        act.select_nth_unstable_by(self.cfg.k, |a, b| b.0.total_cmp(&a.0));
        let mut idx: Vec<u32> = act[..self.cfg.k].iter().map(|a| a.1).collect();
        idx.sort_unstable();
        idx
    }

    fn cosine(f: &Keyframe, h: &[u32]) -> f32 {
        h.iter().map(|&i| f.p[i as usize]).sum::<f32>() / ((h.len() as f32).sqrt() * f.norm)
    }

    /// The keyframe that codes h in the fewest bits, with its cosine (for the vigilance test).
    /// Fewest bits, not highest cosine: cosine favors sharp one-example keyframes over broad
    /// consolidated ones, so after sleep new keyframes would steal inputs from old concepts.
    fn nearest(&self, h: &[u32]) -> Option<(usize, f32)> {
        let (j, _) = self.frames.iter().enumerate().map(|(j, f)| (j, f.data_bits(h))).min_by(|a, b| a.1.total_cmp(&b.1))?;
        Some((j, Self::cosine(&self.frames[j], h)))
    }

    /// Cost of one wrong label. Plain MDL says log2(#labels) (send the right one); a larger `error_bits`
    /// makes sleep discriminative: it will not trade recognition errors for cheaper input coding.
    fn label_bits(&self) -> f32 {
        if self.cfg.error_bits > 0.0 { self.cfg.error_bits } else { (self.n_labels.max(1) as f32).log2() }
    }

    /// Bits to code (h, label) with keyframe j: which keyframe + residual + label fix if j's label is wrong.
    fn code_bits(&self, h: &[u32], label: usize, j: usize) -> f32 {
        let f = &self.frames[j];
        (self.frames.len() as f32).log2() + f.data_bits(h) + if f.label == label { 0.0 } else { self.label_bits() }
    }

    /// Teach one example. Returns the bits it cost to code before learning (the surprise).
    pub fn learn(&mut self, x: &[f32], label: usize) -> f32 {
        let h = self.expand(x);
        self.n_labels = self.n_labels.max(label + 1);
        let bits = match self.nearest(&h) {
            None => raw_bits(self.cfg.d, self.cfg.k),
            Some((j, sim)) => {
                let bits = self.code_bits(&h, label, j);
                if self.frames[j].label == label && sim >= self.cfg.vigilance {
                    let f = &mut self.frames[j];
                    f.n += 1;
                    let a = (1.0 / f.n as f32).max(0.02);
                    for p in f.p.iter_mut() {
                        *p -= a * *p;
                    }
                    for &i in &h {
                        f.p[i as usize] += a;
                    }
                    f.refresh();
                    self.pframes += 1;
                    self.replay.push((h, label));
                    return bits;
                }
                bits
            }
        };
        self.frames.push(Keyframe::from(&h, self.cfg.d, label, self.cfg.prior_strength));
        self.iframes += 1;
        self.replay.push((h, label));
        bits
    }

    /// Bits to code (x, label) under current memory, without learning it (held-out scoring).
    pub fn surprise(&self, x: &[f32], label: usize) -> f32 {
        let h = self.expand(x);
        match self.nearest(&h) {
            None => raw_bits(self.cfg.d, self.cfg.k),
            Some((j, _)) => self.code_bits(&h, label, j),
        }
    }

    pub fn predict(&self, x: &[f32]) -> Option<usize> {
        let h = self.expand(x);
        self.nearest(&h).map(|(j, _)| self.frames[j].label)
    }

    /// Recognition with an episodic fallback (complementary learning systems): answer from keyframes when
    /// the best label beats the best *other* label by at least `margin_bits`; otherwise answer with the
    /// replayed episode whose sparse code overlaps x's the most (1-NN in the replay buffer).
    /// Returns (label, whether episodic memory was consulted). margin_bits = 0 never consults it;
    /// f32::INFINITY always does.
    pub fn predict_with_episodes(&self, x: &[f32], margin_bits: f32) -> (Option<usize>, bool) {
        self.predict_with_episodes_in(x, margin_bits, None)
    }

    /// Keyframe margin of a sparse code: bits of the best rival label minus bits of the best label.
    fn margin_of(&self, h: &[u32]) -> f32 {
        let mut best: Vec<(f32, usize)> = self.frames.iter().map(|f| (f.data_bits(h), f.label)).collect();
        best.sort_by(|a, b| a.0.total_cmp(&b.0));
        let Some(&(b0, l0)) = best.first() else { return 0.0 };
        best.iter().find(|(_, l)| *l != l0).map_or(f32::INFINITY, |(b, _)| *b) - b0
    }

    /// A pruned episodic store: `frac` of the replay buffer, per label.
    /// Boundary: the episodes with the smallest keyframe margin (the close calls). Random: a seeded subset.
    /// Coverage: greedy k-center (farthest-point) on sparse-code overlap, so kept episodes span the label's inputs.
    /// Errors: episodes the keyframes get wrong, then random fill.
    pub fn episode_subset(&self, frac: f32, how: Pick, seed: u64) -> Vec<usize> {
        let mut by: std::collections::BTreeMap<usize, Vec<(f32, usize)>> = std::collections::BTreeMap::new();
        let mut r = Rng::new(seed);
        for (t, (h, l)) in self.replay.iter().enumerate() {
            let key = match how {
                Pick::Boundary => self.margin_of(h),
                Pick::Random | Pick::Coverage => r.uniform(),
                // Errors first (key < 1), then the rest in random order (key in [1, 2)).
                Pick::Errors => r.uniform() + if self.nearest(h).map(|(j, _)| self.frames[j].label) == Some(*l) { 1.0 } else { 0.0 },
            };
            by.entry(*l).or_default().push((key, t));
        }
        let mut out = Vec::new();
        for v in by.values_mut() {
            v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let k = ((v.len() as f32 * frac).ceil() as usize).max(1).min(v.len());
            if how != Pick::Coverage {
                out.extend(v.iter().take(k).map(|x| x.1));
                continue;
            }
            // Farthest-point: start from the first (random-ordered) episode, then repeatedly add the episode
            // whose best overlap with anything kept is smallest.
            let codes: Vec<&[u32]> = v.iter().map(|x| self.replay[x.1].0.as_slice()).collect();
            let mut near = vec![0usize; v.len()]; // best overlap with the kept set
            let mut kept = vec![false; v.len()];
            let mut pick = 0;
            for _ in 0..k {
                kept[pick] = true;
                out.push(v[pick].1);
                for i in 0..v.len() {
                    near[i] = near[i].max(overlap(codes[i], codes[pick]));
                }
                match (0..v.len()).filter(|&i| !kept[i]).min_by_key(|&i| (near[i], i)) {
                    Some(i) => pick = i,
                    None => break,
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// As `predict_with_episodes`, but the episodic store is limited to `subset` (indices into replay).
    pub fn predict_with_episodes_in(&self, x: &[f32], margin_bits: f32, subset: Option<&[usize]>) -> (Option<usize>, bool) {
        let h = self.expand(x);
        let mut best: Vec<(f32, usize)> = self.frames.iter().map(|f| (f.data_bits(&h), f.label)).collect();
        best.sort_by(|a, b| a.0.total_cmp(&b.0));
        let Some(&(b0, l0)) = best.first() else { return (None, false) };
        let rival = best.iter().find(|(_, l)| *l != l0).map_or(f32::INFINITY, |(b, _)| *b);
        if rival - b0 >= margin_bits || self.replay.is_empty() {
            return (Some(l0), false);
        }
        let nn = match subset {
            None => self.replay.iter().max_by_key(|(r, _)| overlap(&h, r)).map(|(_, l)| *l),
            Some(idx) => idx.iter().map(|&t| &self.replay[t]).max_by_key(|(r, _)| overlap(&h, r)).map(|(_, l)| *l),
        };
        (nn, true)
    }

    /// Best cosine between x and any keyframe of `label` (0 if none).
    pub fn similarity_to(&self, x: &[f32], label: usize) -> f32 {
        let h = self.expand(x);
        self.frames.iter().filter(|f| f.label == label).map(|f| Self::cosine(f, &h)).fold(0.0, f32::max)
    }

    /// Nearest keyframe for every replayed input, in parallel.
    fn assign(&self) -> Vec<usize> {
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let chunk = self.replay.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            let hs: Vec<_> = self
                .replay
                .chunks(chunk)
                .map(|part| s.spawn(move || part.iter().map(|(h, _)| self.nearest(h).unwrap().0).collect::<Vec<_>>()))
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    }

    /// Exact description length of everything replayed under the current memory.
    pub fn bits(&self) -> Bits {
        let model = self.frames.iter().map(|f| f.model_bits(self.cfg.q_bits)).sum();
        let data = if self.frames.is_empty() {
            0.0
        } else {
            self.assign().iter().zip(&self.replay).map(|(&j, (h, l))| self.code_bits(h, *l, j)).sum()
        };
        Bits { model, data }
    }

    /// How many replayed inputs the current memory would label wrongly.
    pub fn replay_errors(&self) -> usize {
        if self.frames.is_empty() {
            return 0;
        }
        self.assign().iter().zip(&self.replay).filter(|(j, (_, l))| self.frames[**j].label != *l).count()
    }

    /// Sleep: (1) greedy same-label merges that cut bits, (2) two rounds of re-assign + re-fit each keyframe
    /// to the inputs it codes, dropping keyframes that code none of their own label. Kept only if exact
    /// total bits fall; otherwise memory is restored.
    pub fn sleep(&mut self) -> SleepReport {
        let frames_before = self.frames.len();
        let before = self.bits();
        let mut rep = SleepReport { before, after: before, merges: 0, dropped: 0, frames_before, accepted: false };
        if frames_before < 2 {
            return rep;
        }
        let snapshot = self.frames.clone();

        // (1) Merges. Delta per candidate: the pair's own inputs re-coded by the merged keyframe, plus every
        // other input the merged keyframe would now capture (with its label gain or loss), plus model bits and
        // the global log2(K) saving. Inputs leaving the pair for a third keyframe are not tracked (they are
        // charged as if coded by the merge: conservative); the exact check at the end catches the rest.
        let mut assign = self.assign();
        let mut best: Vec<f32> = assign.iter().zip(&self.replay).map(|(&j, (h, _))| self.frames[j].data_bits(h)).collect();
        let err = self.label_bits();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let mut alive = vec![true; self.frames.len()];
        let mut k_alive = self.frames.len();
        let n_inputs = self.replay.len() as f32;
        // Pair similarities are computed once per label and then updated incrementally: after a merge only
        // pairs touching the merged keyframe change. Rejected pairs stay rejected until one side changes
        // (assignments elsewhere shift slightly, so this is a greedy approximation; the exact check below holds).
        let cos_of = |fa: &Keyframe, fb: &Keyframe| fa.p.iter().zip(&fb.p).map(|(p, q)| p * q).sum::<f32>() / (fa.norm * fb.norm);
        for label in 0..self.n_labels {
            let mut idx: Vec<usize> = (0..self.frames.len()).filter(|&j| alive[j] && self.frames[j].label == label).collect();
            let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
            for (x, &a) in idx.iter().enumerate() {
                for &b in &idx[x + 1..] {
                    let cos = cos_of(&self.frames[a], &self.frames[b]);
                    if cos > 0.3 {
                        pairs.push((cos, a, b));
                    }
                }
            }
            let mut rejected: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
            loop {
                pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then((x.1, x.2).cmp(&(y.1, y.2))));
                let mut accepted: Option<(usize, usize, Keyframe, Vec<(usize, f32)>)> = None;
                for &(_, a, b) in &pairs {
                    if rejected.contains(&(a, b)) {
                        continue;
                    }
                    let (fa, fb) = (&self.frames[a], &self.frames[b]);
                    let m = Keyframe::merged(fa, fb);
                    // Scan every replayed input, in parallel over fixed chunks (summed in chunk order: deterministic).
                    let chunk = self.replay.len().div_ceil(threads).max(1);
                    let (frames, replay, assign_r, best_r, m_r) = (&self.frames, &self.replay, &assign, &best, &m);
                    let parts: Vec<(f32, Vec<(usize, f32)>)> = std::thread::scope(|sc| {
                        let hs: Vec<_> = (0..replay.len())
                            .step_by(chunk)
                            .map(|lo| {
                                sc.spawn(move || {
                                    let (mut d, mut mv) = (0f32, Vec::new());
                                    for t in lo..(lo + chunk).min(replay.len()) {
                                        let (h, l) = &replay[t];
                                        let (cur, bm) = (assign_r[t], m_r.data_bits(h));
                                        if cur == a || cur == b {
                                            d += bm - best_r[t]; // same label as the merge: no label change
                                            mv.push((t, bm));
                                        } else if bm < best_r[t] {
                                            let was_wrong = frames[cur].label != *l;
                                            d += bm - best_r[t] + err * ((m_r.label != *l) as u8 as f32 - was_wrong as u8 as f32);
                                            mv.push((t, bm));
                                        }
                                    }
                                    (d, mv)
                                })
                            })
                            .collect();
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    let d_data: f32 = parts.iter().map(|p| p.0).sum();
                    let moves: Vec<(usize, f32)> = parts.into_iter().flat_map(|p| p.1).collect();
                    let k = k_alive as f32;
                    let q = self.cfg.q_bits;
                    let delta = m.model_bits(q) - fa.model_bits(q) - fb.model_bits(q) + d_data + n_inputs * ((k - 1.0).log2() - k.log2());
                    if delta < 0.0 {
                        accepted = Some((a, b, m, moves));
                        break;
                    }
                    rejected.insert((a, b));
                }
                let Some((a, b, m, moves)) = accepted else { break };
                self.frames[a] = m;
                alive[b] = false;
                for (t, bm) in moves {
                    assign[t] = a;
                    best[t] = bm;
                }
                k_alive -= 1;
                rep.merges += 1;
                let touched = |x: usize, y: usize| x == a || y == a || x == b || y == b;
                pairs.retain(|&(_, x, y)| !touched(x, y));
                rejected.retain(|&(x, y)| !touched(x, y));
                idx.retain(|&j| j != b);
                for &x in &idx {
                    if x != a {
                        let (lo, hi) = (a.min(x), a.max(x));
                        let cos = cos_of(&self.frames[lo], &self.frames[hi]);
                        if cos > 0.3 {
                            pairs.push((cos, lo, hi));
                        }
                    }
                }
            }
        }
        self.compact(&alive);

        // (2) Re-fit: each keyframe becomes the mean of the same-label inputs it codes.
        for _ in 0..2 {
            let assign = self.assign();
            let d = self.cfg.d;
            let mut on = vec![vec![0u32; d]; self.frames.len()];
            let mut cnt = vec![0u32; self.frames.len()];
            for (&j, (h, l)) in assign.iter().zip(&self.replay) {
                if self.frames[j].label == *l {
                    cnt[j] += 1;
                    for &i in h {
                        on[j][i as usize] += 1;
                    }
                }
            }
            let keep: Vec<bool> = cnt.iter().map(|&c| c > 0).collect();
            rep.dropped += keep.iter().filter(|&&k| !k).count();
            for (j, f) in self.frames.iter_mut().enumerate() {
                if cnt[j] > 0 {
                    for (p, &o) in f.p.iter_mut().zip(&on[j]) {
                        *p = o as f32 / cnt[j] as f32;
                    }
                    f.n = cnt[j];
                    f.refresh();
                }
            }
            self.compact(&keep);
        }

        rep.after = self.bits();
        rep.accepted = rep.after.total() < before.total();
        if !rep.accepted {
            self.frames = snapshot;
            rep.after = before;
        }
        rep
    }

    fn compact(&mut self, keep: &[bool]) {
        let mut i = 0;
        self.frames.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
}

/// How a pruned episodic store is chosen (see `Model::episode_subset`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pick {
    Boundary,
    Random,
    Coverage,
    /// Episodes the keyframes misrecognize first (condensed-NN style), then random.
    Errors,
}

/// Number of shared active units between two sorted sparse codes.
fn overlap(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

/// Bits to code k-of-d with no model: log2(C(d, k)).
pub fn raw_bits(d: usize, k: usize) -> f32 {
    (0..k).map(|i| ((d - i) as f64 / (k - i) as f64).log2()).sum::<f64>() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(rng: &mut Rng, base: &[f32]) -> Vec<f32> {
        base.iter().map(|&v| (v + 0.1 * rng.uniform()).min(1.0)).collect()
    }

    fn halves() -> (Vec<f32>, Vec<f32>) {
        ((0..784).map(|i| (i < 392) as u8 as f32).collect(), (0..784).map(|i| (i >= 392) as u8 as f32).collect())
    }

    #[test]
    fn expand_is_k_sorted_unique() {
        let m = Model::new(Config::default(), 784, 1);
        let mut r = Rng::new(2);
        let x: Vec<f32> = (0..784).map(|_| r.uniform()).collect();
        let h = m.expand(&x);
        assert_eq!(h.len(), m.cfg.k);
        assert!(h.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn fast_data_bits_match_brute_force() {
        let mut r = Rng::new(5);
        let d = 64;
        let p: Vec<f32> = (0..d).map(|_| r.uniform()).collect();
        let mut f = Keyframe { p, norm: 0.0, base: 0.0, w: Vec::new(), label: 0, n: 1, strength: 1.0 };
        f.refresh();
        let h: Vec<u32> = vec![1, 7, 30, 63];
        let q: Vec<f32> = f.coding_p().collect();
        let brute: f32 = (0..d).map(|i| -(if h.contains(&(i as u32)) { q[i] } else { 1.0 - q[i] }).log2()).sum();
        assert!((f.data_bits(&h) - brute).abs() < 1e-3, "{} vs {brute}", f.data_bits(&h));
    }

    #[test]
    fn learns_two_concepts_and_compresses() {
        let mut m = Model::new(Config::default(), 784, 1);
        let mut r = Rng::new(3);
        let (a, b) = halves();
        let first = m.learn(&blob(&mut r, &a), 0);
        m.learn(&blob(&mut r, &b), 1);
        let mut last = 0.0;
        for _ in 0..20 {
            last = m.learn(&blob(&mut r, &a), 0);
            m.learn(&blob(&mut r, &b), 1);
        }
        assert!(last < first, "bits should fall: {first} -> {last}");
        let probe = blob(&mut r, &a);
        let (k, s1) = (m.keyframes(), m.surprise(&probe, 0));
        assert_eq!((m.keyframes(), m.surprise(&probe, 0)), (k, s1), "surprise must not change memory");
        assert!(m.surprise(&probe, 0) < m.surprise(&probe, 1), "wrong label costs extra bits");
        assert_eq!(m.predict(&blob(&mut r, &a)), Some(0));
        assert_eq!(m.predict(&blob(&mut r, &b)), Some(1));
    }

    #[test]
    fn episodic_fallback_routes_only_close_calls() {
        let mut m = Model::new(Config::default(), 784, 1);
        let mut r = Rng::new(11);
        let (a, b) = halves();
        for _ in 0..10 {
            m.learn(&blob(&mut r, &a), 0);
            m.learn(&blob(&mut r, &b), 1);
        }
        let x = blob(&mut r, &a);
        assert_eq!(m.predict_with_episodes(&x, 0.0), (Some(0), false), "margin 0 never consults episodes");
        assert_eq!(m.predict_with_episodes(&x, f32::INFINITY), (Some(0), true), "infinite margin always does, and 1-NN agrees here");
        assert_eq!(m.predict_with_episodes(&x, 0.0).0, m.predict(&x));
    }

    #[test]
    fn episode_subset_keeps_fraction_per_label_and_full_matches_unpruned() {
        let mut m = Model::new(Config::default(), 784, 1);
        let mut r = Rng::new(12);
        let (a, b) = halves();
        for _ in 0..20 {
            m.learn(&blob(&mut r, &a), 0);
            m.learn(&blob(&mut r, &b), 1);
        }
        let s = m.episode_subset(0.25, Pick::Boundary, 0);
        assert_eq!(s.len(), 10, "25% of 20 per label");
        assert!(s.windows(2).all(|w| w[0] < w[1]));
        let all: Vec<usize> = (0..40).collect();
        let x = blob(&mut r, &a);
        assert_eq!(m.predict_with_episodes_in(&x, f32::INFINITY, Some(&all)), m.predict_with_episodes(&x, f32::INFINITY));
        assert_eq!(m.episode_subset(0.25, Pick::Random, 3), m.episode_subset(0.25, Pick::Random, 3), "random subset is seeded");
        let c = m.episode_subset(0.25, Pick::Coverage, 3);
        assert_eq!(c.len(), 10);
        assert_eq!(c.iter().filter(|&&t| t % 2 == 0).count(), 5, "coverage keeps 5 per label (inputs alternate labels)");
    }

    #[test]
    fn discriminative_sleep_does_not_add_replay_errors() {
        // Two labels whose inputs overlap: cheap generative merges could blur the boundary.
        let mut r = Rng::new(9);
        let a: Vec<f32> = (0..784).map(|i| (i < 450) as u8 as f32).collect();
        let b: Vec<f32> = (0..784).map(|i| (i >= 334) as u8 as f32).collect();
        let mut m = Model::new(Config { vigilance: 1.01, error_bits: 1000.0, ..Config::default() }, 784, 1);
        for _ in 0..25 {
            m.learn(&blob(&mut r, &a), 0);
            m.learn(&blob(&mut r, &b), 1);
        }
        let before = m.replay_errors();
        let rep = m.sleep();
        assert!(rep.after.total() <= rep.before.total());
        assert!(m.replay_errors() <= before, "errors {before} -> {}", m.replay_errors());
        assert!(m.keyframes() < 50, "should still merge within a label: {}", m.keyframes());
    }

    #[test]
    fn sleep_merges_duplicates_and_never_raises_bits() {
        // vigilance 1.01 forces a new keyframe per input: many redundant keyframes per concept.
        let mut m = Model::new(Config { vigilance: 1.01, ..Config::default() }, 784, 1);
        let mut r = Rng::new(4);
        let (a, b) = halves();
        for _ in 0..30 {
            m.learn(&blob(&mut r, &a), 0);
            m.learn(&blob(&mut r, &b), 1);
        }
        assert_eq!(m.keyframes(), 60);
        let rep = m.sleep();
        assert!(rep.accepted && rep.after.total() < rep.before.total());
        assert!(m.keyframes() < 20, "keyframes after sleep: {}", m.keyframes());
        assert_eq!(m.predict(&blob(&mut r, &a)), Some(0));
        assert_eq!(m.predict(&blob(&mut r, &b)), Some(1));
        let again = m.sleep();
        assert!(again.after.total() <= again.before.total());
    }
}
