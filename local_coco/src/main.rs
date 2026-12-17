//! Atharva Keskar, Romit Basak, Darshan Kedari · 2026-12-15 · CS 7170 Advanced Perception
//! Train the COCO crop classifier on four tasks and write a KFM1 checkpoint after each task.
//! Set KF_FEATS to a working copy of the crops. With screen=audit, the learner also records
//! suspected label errors in screen_flags.tsv for the review experiment.
use std::time::Instant;

struct Sample {
    px: Vec<f32>,
    label: usize,
    group: String,
}

pub struct Rng(u64);

impl Rng {
    /// Initialize from the supplied seed or anchor.
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    /// SplitMix64.
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// Draw a reproducible shuffle index.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const YOUNG: usize = 20;
const RNG_SALT: u64 = 0x3A_F01D; // Mem's RNG starts at seed ^ RNG_SALT
const LN2: f32 = std::f32::consts::LN_2;

#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    pub r: usize,
    pub z: f32,
    pub q: f32,
    pub one: bool,   // control: sleep forces one patch per class
    pub fast: bool,  // speedup: bits from cached dots (u.x, x.mu) in 8-lane loops
    pub par: bool,   // speedup: exam over all cores
    pub shrink: f32, // pseudo-count k: patch variances shrink toward isotropic by k / (n + k) (0 = plain PPCA)
}

struct Kf {
    label: usize,
    mu: Vec<f32>,
    u: Vec<Vec<f32>>,    // unit, orthogonal directions
    lam: Vec<f32>,       // variance along each direction
    s2: f32,             // per-dim variance off the patch
    logdet: f32,         // sum ln lam + (d - r) ln s2, cached
    raw: Vec<Vec<f32>>,  // members not yet compressed
    coef: Vec<Vec<f32>>, // compressed P-frames: r numbers each, relative to (mu, u); may be fewer than cnt or dropped
    cnt: usize, // compressed members: the frozen count scoring uses, kept when coefficients are discarded
    gate: f32,  // spawn threshold in bits
    next_fit: usize,
    mu_sq: f32, // |mu|^2 and u_k . mu, cached for the sparse (fly code) path
    umu: Vec<f32>,
}

impl Kf {
    /// Count both live and frozen members.
    fn n(&self) -> usize {
        self.raw.len() + self.cnt
    }
    /// Initialize from the supplied seed or anchor.
    fn new(x: &[f32], label: usize, s2: f32) -> Self {
        let mut k = Kf {
            label,
            mu: x.to_vec(),
            u: vec![],
            lam: vec![],
            s2,
            logdet: 0.0,
            raw: vec![x.to_vec()],
            coef: vec![],
            cnt: 0,
            gate: f32::INFINITY,
            next_fit: YOUNG,
            mu_sq: 0.0,
            umu: vec![],
        };
        k.logdet = x.len() as f32 * s2.ln();
        k.cache();
        k
    }
    /// Precompute anchor terms for scoring.
    fn cache(&mut self) {
        self.mu_sq = dot(&self.mu, &self.mu);
        self.umu = self.u.iter().map(|u| dot(u, &self.mu)).collect();
    }
    /// Same as `bits`, from cached dots: |x - mu|^2 = xx - 2 x.mu + |mu|^2, c_k = u_k.x - u_k.mu. `xx` = |x|^2.
    fn bits_fast(&self, x: &[f32], xx: f32) -> f32 {
        let mut res = xx - 2.0 * dot8(x, &self.mu) + self.mu_sq;
        let mut quad = 0.0;
        for ((u, l), um) in self.u.iter().zip(&self.lam).zip(&self.umu) {
            let c = dot8(u, x) - um;
            res -= c * c;
            quad += c * c / l;
        }
        0.5 * (quad + res.max(0.0) / self.s2 + self.logdet) / LN2
    }
    /// Same as `bits` for a binary input given by its ON units, in O(k r) instead of O(d r).
    fn bits_idx(&self, h: &[u32]) -> f32 {
        let mut res =
            h.len() as f32 + self.mu_sq - 2.0 * h.iter().map(|&i| self.mu[i as usize]).sum::<f32>();
        let mut quad = 0.0;
        for ((u, l), um) in self.u.iter().zip(&self.lam).zip(&self.umu) {
            let c = h.iter().map(|&i| u[i as usize]).sum::<f32>() - um;
            res -= c * c;
            quad += c * c / l;
        }
        0.5 * (quad + res.max(0.0) / self.s2 + self.logdet) / LN2
    }
    /// PPCA code length of x in bits (without the label-share term; constants shared by every keyframe dropped).
    /// Compute the dense PPCA code length.
    fn bits(&self, x: &[f32]) -> f32 {
        let mut res = 0.0;
        for (a, b) in x.iter().zip(&self.mu) {
            res += (a - b) * (a - b);
        }
        let mut quad = 0.0;
        for (u, l) in self.u.iter().zip(&self.lam) {
            let c: f32 = u
                .iter()
                .zip(x.iter().zip(&self.mu))
                .map(|(u, (a, b))| u * (a - b))
                .sum();
            res -= c * c;
            quad += c * c / l;
        }
        0.5 * (quad + res.max(0.0) / self.s2 + self.logdet) / LN2
    }
    /// Recover samples for refitting.
    fn points(&self) -> Vec<Vec<f32>> {
        debug_assert!(
            self.cnt == 0,
            "frozen keyframes are never refit; their coefficients may be partial"
        );
        let mut p: Vec<Vec<f32>> = self
            .coef
            .iter()
            .map(|c| rebuild(&self.mu, &self.u, c))
            .collect();
        p.extend(self.raw.iter().cloned());
        p
    }
}

/// Decode one example from its local coordinates.
fn rebuild(mu: &[f32], u: &[Vec<f32>], c: &[f32]) -> Vec<f32> {
    let mut x = mu.to_vec();
    for (u, c) in u.iter().zip(c) {
        for (x, u) in x.iter_mut().zip(u) {
            *x += c * u;
        }
    }
    x
}

/// Dot product in 8 independent lanes so the compiler can vectorize it.
/// Accumulate a dot product in eight lanes.
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Compute the inner product.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot8(a, b)
}

/// Fit (mu, top-r directions, variances) to points by subspace iteration on the delta covariance.
fn fit(label: usize, pts: Vec<Vec<f32>>, r: usize, z: f32, shrink: f32, rng: &mut Rng) -> Kf {
    let (n, d) = (pts.len(), pts[0].len());
    let mut mu = vec![0f32; d];
    for p in &pts {
        mu.iter_mut().zip(p).for_each(|(m, v)| *m += v / n as f32);
    }
    let del: Vec<Vec<f32>> = pts
        .iter()
        .map(|p| p.iter().zip(&mu).map(|(a, b)| a - b).collect())
        .collect();
    let tot: f32 = del.iter().map(|v| dot(v, v)).sum::<f32>() / n as f32;
    let r = r.min(n / 10).min(d.saturating_sub(1)); // keep residual dimensions and at least ~10 members per direction
    let mut q: Vec<Vec<f32>> = (0..r)
        .map(|_| {
            (0..d)
                .map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
                .collect()
        })
        .collect();
    for _ in 0..12 {
        let mut y = vec![vec![0f32; d]; r];
        for v in &del {
            for (yk, qk) in y.iter_mut().zip(&q) {
                let c = dot(v, qk);
                yk.iter_mut().zip(v).for_each(|(a, b)| *a += c * b);
            }
        }
        for k in 0..r {
            for j in 0..k {
                let c = dot(&y[k], &y[j]);
                let yj = y[j].clone();
                y[k].iter_mut().zip(&yj).for_each(|(a, b)| *a -= c * b);
            }
            let nrm = dot(&y[k], &y[k]).sqrt().max(1e-12);
            y[k].iter_mut().for_each(|a| *a /= nrm);
        }
        q = y;
    }
    let mut lam: Vec<f32> = q
        .iter()
        .map(|u| del.iter().map(|v| dot(v, u).powi(2)).sum::<f32>() / n as f32)
        .collect();
    let s2 = ((tot - lam.iter().sum::<f32>()) / (d - r) as f32).max(1e-4);
    // Shrinkage (Ledoit-Wolf style, as a conjugate prior with `shrink` pseudo-points): in-sample PPCA overstates the
    // variance along fitted directions and understates it off them, so held-out points look far costlier than members.
    let (b, v) = (shrink / (n as f32 + shrink), tot / d as f32);
    let s2 = ((1.0 - b) * s2 + b * v).max(1e-4);
    lam.iter_mut()
        .for_each(|l| *l = ((1.0 - b) * *l + b * v).max(s2 * 1.0001));
    let logdet = lam.iter().map(|l| l.ln()).sum::<f32>() + (d - r) as f32 * s2.ln();
    let mut k = Kf {
        label,
        mu,
        u: q,
        lam,
        s2,
        logdet,
        raw: pts,
        coef: vec![],
        cnt: 0,
        gate: f32::INFINITY,
        next_fit: (2 * n).max(YOUNG),
        mu_sq: 0.0,
        umu: vec![],
    };
    k.cache();
    if n >= YOUNG {
        let c: Vec<f32> = k.raw.iter().map(|p| k.bits(p)).collect();
        let m = c.iter().sum::<f32>() / n as f32;
        let sd = (c.iter().map(|v| (v - m).powi(2)).sum::<f32>() / n as f32).sqrt();
        k.gate = m + z * sd;
    }
    k
}

/// Total description length of a keyframe's points: data bits + bits to say which of the label's keyframes
/// (-log2 of its share of the `n_label` points, as scoring charges) + q bits per stored float (anchor + directions).
fn total_bits(k: &Kf, q: f32, n_label: usize) -> f64 {
    let n = k.n() as f64;
    k.points().iter().map(|p| k.bits(p) as f64).sum::<f64>()
        - n * (n / n_label.max(1) as f64).log2()
        + q as f64 * (k.mu.len() * (1 + k.u.len())) as f64
}

/// 2-means split of a patch's points; Some(halves) if both can hold a patch and total bits drop.
fn split_patch(k: &Kf, cfg: Cfg, n_label: usize, rng: &mut Rng) -> Option<(Kf, Kf)> {
    let pts = k.points();
    if pts.len() < 2 * YOUNG {
        return None;
    }
    // init: a random point and the point farthest from it
    let a0 = rng.below(pts.len());
    let b0 = (0..pts.len())
        .max_by(|&i, &j| d2(&pts[i], &pts[a0]).total_cmp(&d2(&pts[j], &pts[a0])))
        .unwrap();
    let (mut ca, mut cb) = (pts[a0].clone(), pts[b0].clone());
    let mut side = vec![false; pts.len()];
    for _ in 0..10 {
        side = pts.iter().map(|p| d2(p, &cb) < d2(p, &ca)).collect();
        let mean = |want: bool| -> Option<Vec<f32>> {
            let m: Vec<&Vec<f32>> = pts
                .iter()
                .zip(&side)
                .filter(|(_, s)| **s == want)
                .map(|(p, _)| p)
                .collect();
            (!m.is_empty()).then(|| {
                (0..m[0].len())
                    .map(|d| m.iter().map(|p| p[d]).sum::<f32>() / m.len() as f32)
                    .collect()
            })
        };
        match (mean(false), mean(true)) {
            (Some(x), Some(y)) => (ca, cb) = (x, y),
            _ => return None,
        }
    }
    let (pa, pb): (Vec<_>, Vec<_>) = pts.into_iter().zip(side).partition(|(_, s)| !*s);
    if pa.len() < YOUNG || pb.len() < YOUNG {
        return None;
    }
    let x = fit(
        k.label,
        pa.into_iter().map(|p| p.0).collect(),
        cfg.r,
        cfg.z,
        cfg.shrink,
        rng,
    );
    let y = fit(
        k.label,
        pb.into_iter().map(|p| p.0).collect(),
        cfg.r,
        cfg.z,
        cfg.shrink,
        rng,
    );
    (total_bits(&x, cfg.q, n_label) + total_bits(&y, cfg.q, n_label)
        < total_bits(k, cfg.q, n_label))
    .then_some((x, y))
}

/// Reconstruction of compressed training episodes, as relative squared error |x - rebuilt|^2 / |x|^2 summed over
/// episodes (paired with the keyframe they were compressed into): `anchor` = anchor only (all a compact memory can
/// rebuild), `delta` = anchor + all r coefficients, `sel` = coefficients where retained, else the anchor fallback.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rec {
    pub n: u64,
    pub kept: u64,
    pub anchor: f64,
    pub delta: f64,
    pub sel: f64,
}

impl Rec {
    /// Combine per-label reconstruction totals.
    fn add(&mut self, o: Rec) {
        (self.n, self.kept) = (self.n + o.n, self.kept + o.kept);
        (self.anchor, self.delta, self.sel) = (
            self.anchor + o.anchor,
            self.delta + o.delta,
            self.sel + o.sel,
        );
    }
}

/// One label's sleep: refit, greedy nearest-anchor merges while total bits drop, then compress P-frames.
/// `retain` = Some(tau): keep a P-frame's coefficients only if they cut its reconstruction error over the anchor by
/// at least tau (relative); None keeps all.
fn sleep_label(kfs: Vec<Kf>, cfg: Cfg, seed: u64, retain: Option<f32>) -> (Vec<Kf>, usize, Rec) {
    let mut rng = Rng::new(seed);
    let label = kfs[0].label;
    let merged0 = kfs.len() - 1;
    let n_label: usize = kfs.iter().map(|k| k.n()).sum();
    let mut kfs: Vec<Kf> = if cfg.one {
        vec![fit(
            label,
            kfs.iter().flat_map(|k| k.points()).collect(),
            cfg.r,
            cfg.z,
            cfg.shrink,
            &mut rng,
        )]
    } else {
        // Keyframes too small to hold a patch are folded into their nearest big one before MDL merging;
        // otherwise thousands of singletons either survive as noise or drag MDL into one patch per class.
        let (big, small): (Vec<Kf>, Vec<Kf>) = kfs.into_iter().partition(|k| k.n() >= YOUNG);
        if big.is_empty() {
            vec![fit(
                label,
                small.iter().flat_map(|k| k.points()).collect(),
                cfg.r,
                cfg.z,
                cfg.shrink,
                &mut rng,
            )]
        } else {
            let mut pts: Vec<Vec<Vec<f32>>> = big.iter().map(|k| k.points()).collect();
            for k in &small {
                let j = (0..big.len())
                    .min_by(|&a, &b| d2(&big[a].mu, &k.mu).total_cmp(&d2(&big[b].mu, &k.mu)))
                    .unwrap();
                pts[j].extend(k.points());
            }
            pts.into_iter()
                .map(|p| fit(label, p, cfg.r, cfg.z, cfg.shrink, &mut rng))
                .collect()
        }
    };
    let mut merged = if cfg.one { merged0 } else { 0 };
    if !cfg.one {
        // MDL split, the dual of merge: try 2-means on each patch, keep the halves if total bits drop.
        // Online growth makes one broad first patch per class; splitting is what finds the class's modes.
        let mut todo = kfs;
        kfs = vec![];
        while let Some(k) = todo.pop() {
            match split_patch(&k, cfg, n_label, &mut rng) {
                Some((x, y)) => {
                    todo.push(x);
                    todo.push(y);
                }
                None => kfs.push(k),
            }
        }
    }
    loop {
        // each keyframe's nearest anchor
        let mut pairs: Vec<(f32, usize, usize)> = (0..kfs.len())
            .filter_map(|a| {
                (0..kfs.len())
                    .filter(|&b| b != a)
                    .map(|b| {
                        (
                            kfs[a]
                                .mu
                                .iter()
                                .zip(&kfs[b].mu)
                                .map(|(x, y)| (x - y) * (x - y))
                                .sum::<f32>(),
                            a.min(b),
                            a.max(b),
                        )
                    })
                    .min_by(|x, y| x.0.total_cmp(&y.0))
            })
            .collect();
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        pairs.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2);
        let mut done = vec![false; kfs.len()];
        let mut out: Vec<Kf> = vec![];
        let mut any = false;
        for &(_, a, b) in &pairs {
            if done[a] || done[b] {
                continue;
            }
            let mut pts = kfs[a].points();
            pts.extend(kfs[b].points());
            let m = fit(kfs[a].label, pts, cfg.r, cfg.z, cfg.shrink, &mut rng);
            if total_bits(&m, cfg.q, n_label)
                < total_bits(&kfs[a], cfg.q, n_label) + total_bits(&kfs[b], cfg.q, n_label)
            {
                done[a] = true;
                done[b] = true;
                out.push(m);
                merged += 1;
                any = true;
            }
        }
        for (i, k) in kfs.into_iter().enumerate() {
            if !done[i] {
                out.push(k);
            }
        }
        kfs = out;
        if !any {
            break;
        }
    }
    let mut rec = Rec::default();
    for k in kfs.iter_mut() {
        let raw = std::mem::take(&mut k.raw);
        k.cnt += raw.len();
        for p in &raw {
            let c: Vec<f32> =
                k.u.iter()
                    .map(|u| {
                        u.iter()
                            .zip(p.iter().zip(&k.mu))
                            .map(|(u, (a, b))| u * (a - b))
                            .sum()
                    })
                    .collect();
            let nx = dot(p, p).max(1e-6) as f64;
            let ea = d2(p, &k.mu) as f64 / nx;
            let er = d2(p, &rebuild(&k.mu, &k.u, &c)) as f64 / nx;
            let keep = retain.map_or(true, |t| ea - er >= t as f64 * ea);
            rec.add(Rec {
                n: 1,
                kept: keep as u64,
                anchor: ea,
                delta: er,
                sel: if keep { er } else { ea },
            });
            if keep {
                k.coef.push(c);
            }
        }
    }
    (kfs, merged, rec)
}

struct Inp {
    h: Option<Vec<u32>>,
    xx: f32,
}

/// What the learn-time label screen does with a row it questions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScreenAction {
    Audit,   // learn the row as labelled; only log the comparison
    Drop,    // do not learn the row
    Relabel, // learn the row under the label the memory prefers
}

/// Learn-time label screen (`coco-inc screen=audit|drop|relabel [margin=B] [warm=N] [ownz=Z]`): before a row joins its
/// label, ask whether the memory as it stands explains the row more cheaply under some other label.
#[derive(Clone, Copy, Debug)]
pub struct Screen {
    pub margin: f32, // bits the best other label must save over the claimed label before the row is questioned
    pub warm: usize, // the claimed label must already hold this many rows; fewer and its keyframes say too little
    pub ignore: usize, // a label never screened and never suggested (background)
    pub own_z: Option<f32>, // also require the row to be an outlier for its claimed label: its bits above that label's running mean by this many sd
    pub action: ScreenAction,
}

/// One row the screen could compare (the claimed label was warm and another label had keyframes).
#[derive(Clone, Debug)]
pub struct Screened {
    pub row: usize, // index into the caller's list of training rows
    pub claimed: usize,
    pub other: usize,    // the cheapest other label
    pub saved_bits: f32, // bits under the claimed label minus bits under `other` (negative: the claim is the cheaper)
    pub own_bits: f32,   // bits under the claimed label
    pub own_z: f32, // own_bits as sd above the mean bits of the rows the claimed label has learned so far (NaN while that label has too few)
    pub flagged: bool, // saved_bits > margin, and own_z above the screen's threshold when it has one
}

pub struct Mem {
    cfg: Cfg,
    kfs: Vec<Kf>,
    per_label: Vec<usize>,
    s2_young: (f32, usize), // running mean of per-dim delta variance of P-frames, for new isotropic keyframes
    pub iframes: usize,
    pub pframes: usize,
    rng: Rng,
    pub sparse: bool, // inputs are binary fly codes: score over their ON units only
    pub retain: Option<f32>, // selective episodic retention at sleep (see sleep_label); None = keep every P-frame
    pub rec: Rec,            // reconstruction of every compressed episode
    pub screen: Option<Screen>, // learn-time label screen used by `learn_screened`; None = learn every row as labelled
    pub screened: Vec<Screened>, // every row the screen compared, in learning order
    own_stats: Vec<(f64, f64, f64)>, // per label: count, mean and sum of squared deviations of the bits its learned rows cost on arrival
}

impl Mem {
    /// Initialize from the supplied seed or anchor.
    pub fn new(cfg: Cfg, seed: u64) -> Self {
        Mem {
            cfg,
            kfs: vec![],
            per_label: vec![0; 64],
            s2_young: (0.05, 1),
            iframes: 0,
            pframes: 0,
            rng: Rng::new(seed ^ RNG_SALT),
            sparse: false,
            retain: None,
            rec: Rec::default(),
            screen: None,
            screened: vec![],
            own_stats: vec![],
        }
    }
    /// Discard every compressed P-frame's coefficients. Scores, the KFM1 export and later learning do not change:
    /// frozen keyframes keep their member count in `cnt` and are never refit.
    pub fn drop_deltas(&mut self) {
        self.kfs.iter_mut().for_each(|k| k.coef = vec![]);
    }
    /// Per-input values shared by every keyframe's score: ON units (sparse inputs) and |x|^2.
    fn on(&self, x: &[f32]) -> Inp {
        Inp {
            h: self.sparse.then(|| {
                (0..x.len() as u32)
                    .filter(|&i| x[i as usize] > 0.5)
                    .collect()
            }),
            xx: dot8(x, x),
        }
    }
    /// Select the configured code-length implementation.
    fn kbits(&self, k: &Kf, x: &[f32], inp: &Inp) -> f32 {
        match &inp.h {
            Some(h) => k.bits_idx(h),
            None if self.cfg.fast => k.bits_fast(x, inp.xx),
            None => k.bits(x),
        }
    }
    /// Include the within-class component cost.
    fn cost_h(&self, j: usize, x: &[f32], inp: &Inp) -> f32 {
        let k = &self.kfs[j];
        self.kbits(k, x, inp) - (k.n() as f32 / self.per_label[k.label] as f32).log2()
    }
    /// Write the memory for Python inference: "KFM1", K, D, then per keyframe: label, r, s2, logdet,
    /// prior bits (-log2 share of its label), mu[D], lam[r], u[r][D]; all little-endian u32 / f32.
    pub fn export(&self, path: &str) -> std::io::Result<()> {
        write_new(path, &self.export_bytes())
    }
    /// The KFM1 bytes `export` writes.
    pub fn export_bytes(&self) -> Vec<u8> {
        let mut b: Vec<u8> = b"KFM1".to_vec();
        let d = self.kfs.first().map_or(0, |k| k.mu.len());
        b.extend((self.kfs.len() as u32).to_le_bytes());
        b.extend((d as u32).to_le_bytes());
        for k in &self.kfs {
            b.extend((k.label as u32).to_le_bytes());
            b.extend((k.u.len() as u32).to_le_bytes());
            let prior = -(k.n() as f32 / self.per_label[k.label] as f32).log2();
            for v in [k.s2, k.logdet, prior]
                .iter()
                .chain(&k.mu)
                .chain(&k.lam)
                .chain(k.u.iter().flatten())
            {
                b.extend(v.to_le_bytes());
            }
        }
        b
    }
    /// Route one labeled feature to a live patch.
    pub fn learn(&mut self, x: &[f32], label: usize) {
        if label >= self.per_label.len() {
            self.per_label.resize(label + 1, 0);
        }
        self.per_label[label] += 1;
        // The label is known while learning: join the cheapest keyframe of this label if x is within its gate.
        let h = self.on(x);
        // Frozen (compressed) keyframes never take new members: a label taught again grows new keyframes beside them.
        let own = (0..self.kfs.len())
            .filter(|&j| self.kfs[j].label == label && !self.kfs[j].raw.is_empty())
            .map(|j| (j, self.cost_h(j, x, &h)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((j, _)) = own {
            let k = &self.kfs[j];
            if self.kbits(k, x, &h) <= k.gate {
                // isotropic variance for new keyframes, from fitted ones only: a young keyframe's anchor is its first
                // sample, so its spread around it is about twice the true variance
                if k.n() >= YOUNG {
                    let dv = x
                        .iter()
                        .zip(&k.mu)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f32>()
                        / x.len() as f32;
                    let (m, c) = self.s2_young;
                    self.s2_young = (m + (dv - m) / (c + 1) as f32, c + 1);
                }
                self.kfs[j].raw.push(x.to_vec());
                self.pframes += 1;
                if self.kfs[j].n() >= self.kfs[j].next_fit {
                    let k = self.kfs.swap_remove(j);
                    let pts = k.points();
                    let f = fit(
                        k.label,
                        pts,
                        self.cfg.r,
                        self.cfg.z,
                        self.cfg.shrink,
                        &mut self.rng,
                    );
                    self.kfs.push(f);
                }
                return;
            }
        }
        self.kfs.push(Kf::new(x, label, self.s2_young.0.max(1e-3)));
        self.iframes += 1;
    }
    /// Compare the claimed label of a row with the best other label under the memory as it stands.
    ///
    /// # Arguments
    /// * `x` - the row's feature vector.
    /// * `label` - the label the row claims.
    /// * `s` - the screen settings (`warm` and `ignore` decide whether the row is compared).
    ///
    /// # Returns
    /// `Some((other label, bits under the claimed label minus bits under the other))`; `None` when the claimed label is
    /// ignored or holds fewer than `warm` rows, or when the claimed label or every other label has no keyframe.
    pub fn compare(&self, x: &[f32], label: usize, s: &Screen) -> Option<(usize, f32)> {
        self.compare_full(x, label, s)
            .map(|(other, saved, _)| (other, saved))
    }

    /// `compare`, also giving the bits under the claimed label.
    ///
    /// # Arguments
    /// * `x`, `label`, `s` - as for `compare`.
    ///
    /// # Returns
    /// `Some((other label, saved bits, bits under the claimed label))`, or `None` in the cases `compare` gives `None`.
    pub fn compare_full(&self, x: &[f32], label: usize, s: &Screen) -> Option<(usize, f32, f32)> {
        if label == s.ignore || self.per_label.get(label).copied().unwrap_or(0) < s.warm {
            return None;
        }
        let h = self.on(x);
        let mut own = f32::INFINITY;
        let mut other = (usize::MAX, f32::INFINITY);
        for j in 0..self.kfs.len() {
            let l = self.kfs[j].label;
            let c = self.cost_h(j, x, &h);
            if l == label {
                own = own.min(c);
            } else if l != s.ignore && c < other.1 {
                other = (l, c);
            }
        }
        (own.is_finite() && other.0 != usize::MAX).then(|| (other.0, own - other.1, own))
    }

    /// `learn`, with the label screen applied when `self.screen` is set. With no screen this is exactly `learn`.
    ///
    /// Every row the screen can compare is logged in `self.screened`. A row is flagged when it saves more than `margin`
    /// bits under another label and, if `own_z` is set, is an outlier for its claimed label. Audit learns it as labelled,
    /// Drop skips it, Relabel learns it under the other label.
    ///
    /// # Arguments
    /// * `x` - the row's feature vector.
    /// * `label` - the label the row claims.
    /// * `row` - the row's number in the caller's list, for the log.
    ///
    /// # Returns
    /// `true` if the row was learned (under either label), `false` if it was dropped.
    pub fn learn_screened(&mut self, x: &[f32], label: usize, row: usize) -> bool {
        if let Some(s) = self.screen {
            if let Some((other, saved, own)) = self.compare_full(x, label, &s) {
                // how unusual the row is for its claimed label, against the rows that label has taken so far
                let (n, mean, m2) = self.own_stats.get(label).copied().unwrap_or_default();
                let own_z = if n >= 10.0 {
                    ((own as f64 - mean) / (m2 / (n - 1.0)).sqrt().max(1e-9)) as f32
                } else {
                    f32::NAN
                };
                let flagged = saved > s.margin && s.own_z.map_or(true, |t| own_z > t);
                self.screened.push(Screened {
                    row,
                    claimed: label,
                    other,
                    saved_bits: saved,
                    own_bits: own,
                    own_z,
                    flagged,
                });
                if flagged {
                    match s.action {
                        ScreenAction::Audit => {}
                        ScreenAction::Drop => return false,
                        ScreenAction::Relabel => {
                            self.learn(x, other);
                            return true;
                        }
                    }
                }
                if self.own_stats.len() <= label {
                    self.own_stats.resize(label + 1, (0.0, 0.0, 0.0));
                }
                let st = &mut self.own_stats[label];
                st.0 += 1.0;
                let d = own as f64 - st.1;
                st.1 += d / st.0;
                st.2 += d * (own as f64 - st.1);
            }
        }
        self.learn(x, label);
        true
    }

    /// Refit, merge same-label nearest-anchor pairs while total bits drop, then compress P-frames.
    /// Labels never merge with each other, so each label sleeps on its own thread.
    pub fn sleep(&mut self) -> (usize, usize) {
        let cfg = self.cfg;
        // Compressed keyframes stay frozen (learn never adds to them): points rebuilt from coefficients lie on the
        // patch exactly, so a refit would shrink s2 to its floor and make every real input look surprising.
        let (frozen, old): (Vec<Kf>, Vec<Kf>) = std::mem::take(&mut self.kfs)
            .into_iter()
            .partition(|k| k.raw.is_empty());
        let mut groups: std::collections::BTreeMap<usize, Vec<Kf>> = Default::default();
        for k in old {
            groups.entry(k.label).or_default().push(k);
        }
        let jobs: Vec<(Vec<Kf>, u64)> =
            groups.into_values().map(|g| (g, self.rng.next())).collect();
        let retain = self.retain;
        let done: Vec<(Vec<Kf>, usize, Rec)> = std::thread::scope(|sc| {
            let hs: Vec<_> = jobs
                .into_iter()
                .map(|(g, seed)| sc.spawn(move || sleep_label(g, cfg, seed, retain)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let merged = done.iter().map(|d| d.1).sum();
        done.iter().for_each(|d| self.rec.add(d.2));
        self.kfs = done.into_iter().flat_map(|d| d.0).chain(frozen).collect();
        (merged, self.kfs.len())
    }
    /// Count all patches currently in memory.
    pub fn keyframes(&self) -> usize {
        self.kfs.len()
    }
}

/// Squared distance for clustering and reconstruction.
fn d2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Only the new copy may receive checkpoints and screening output.
fn feats_dir() -> String {
    let dir = std::env::var("KF_FEATS").expect("set KF_FEATS to the study copy");
    assert!(!dir.is_empty(), "empty KF_FEATS");
    format!("{}/", dir.trim_end_matches('/'))
}
const BG: usize = 80;

/// Load a nonempty crop split from matching .f32 features and .tsv labels.
/// Scaling each vector to norm sqrt(D) keeps the variance floor small relative to the residuals.
fn coco_read(name: &str) -> Vec<Sample> {
    let rows = read_split(&feats_dir(), name).unwrap_or_else(|e| panic!("{e}"));
    assert!(!rows.is_empty(), "{name}: no rows");
    rows
}

/// coco_read for any directory (trailing '/' optional). A zero-byte .f32/.tsv pair is a valid empty split.
fn read_split(dir: &str, name: &str) -> Result<Vec<Sample>, String> {
    let dir = format!("{}/", dir.trim_end_matches('/'));
    let raw =
        std::fs::read(format!("{dir}{name}.f32")).map_err(|e| format!("{dir}{name}.f32: {e}"))?;
    let tsv = std::fs::read_to_string(format!("{dir}{name}.tsv"))
        .map_err(|e| format!("{dir}{name}.tsv: {e}"))?;
    let rows: Vec<&str> = tsv.lines().collect();
    if rows.is_empty() {
        return if raw.is_empty() {
            Ok(vec![])
        } else {
            Err(format!("{name}: .f32 has data but .tsv has no rows"))
        };
    }
    let d = raw.len() / 4 / rows.len();
    if d == 0 || raw.len() != rows.len() * d * 4 {
        return Err(format!("{name}: .f32 size does not match .tsv rows"));
    }
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            let mut px: Vec<f32> = raw[i * d * 4..(i + 1) * d * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if !px.iter().all(|v| v.is_finite()) {
                return Err(format!("{name}: row {i} is not finite"));
            }
            let n = dot(&px, &px).sqrt().max(1e-6) / (d as f32).sqrt();
            px.iter_mut().for_each(|v| *v /= n);
            let f: Vec<&str> = r.split('\t').collect();
            let label: i64 = f
                .get(5)
                .and_then(|l| l.parse().ok())
                .ok_or_else(|| format!("{name}: row {i} has no integer label"))?;
            if label < 0 {
                return Err(format!(
                    "{name}: unlabelled rows (proposals) are not training data"
                ));
            }
            Ok(Sample {
                px,
                label: label as usize,
                group: f[0].to_string(),
            })
        })
        .collect()
}
/// Learn four tasks with the learn-time label screen when `screen` is set. The shuffle is the same with or without it.
/// `Mem::screened` numbers rows by their index in `train`.
///
/// # Arguments
/// * `cfg`, `train`, `tasks`, `seed`, `after` - as for `coco_learn_each`.
/// * `screen` - the label screen to apply, or `None` for plain learning.
///
/// # Returns
/// The memory after the last task, with `screened` holding the log when a screen was set.
fn coco_learn_screened(
    cfg: Cfg,
    train: &[Sample],
    tasks: &[Vec<usize>],
    seed: u64,
    screen: Option<Screen>,
    mut after: impl FnMut(usize, &Mem),
) -> Mem {
    let mut m = Mem::new(cfg, seed);
    m.screen = screen;
    let mut rng = Rng::new(seed ^ 0xC0C0);
    for (i, t) in tasks.iter().enumerate() {
        let mut g: Vec<(usize, &Sample)> = train
            .iter()
            .enumerate()
            .filter(|(_, s)| t.contains(&s.label))
            .collect();
        for i in (1..g.len()).rev() {
            g.swap(i, rng.below(i + 1));
        }
        for (row, s) in g {
            m.learn_screened(&s.px, s.label, row);
        }
        m.sleep();
        after(i, &m);
    }
    m
}

/// Fit four tasks on a copy of the COCO features, withholding calibration images.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t = Instant::now();
    let dir = feats_dir();
    let kv = |k: &str, d: f32| {
        args.iter()
            .find_map(|a| a.strip_prefix(&format!("{k}=")))
            .map_or(d, |v| v.parse().expect("bad number"))
    };
    let cfg = Cfg {
        r: kv("r", 16.0) as usize,
        z: kv("z", 3.0),
        q: kv("q", 4.0),
        one: false,
        fast: true,
        par: true,
        shrink: kv("shrink", 300.0),
    };

    let mut train = Vec::new();
    for name in ["train_gt", "train_bg", "train_pos", "train_hneg"] {
        train.extend(
            coco_read(name)
                .into_iter()
                .filter(|s| s.group.parse::<u64>().unwrap() % 10 != 1),
        );
    }
    // class-incremental run for scripts/cil_baselines.py: one memory learns 4 tasks of 20 classes in order
    // (background in task 1) and is exported after each task
    let tasks: Vec<Vec<usize>> = (0..4)
        .map(|i| {
            (i * 20..(i + 1) * 20)
                .chain((i == 0).then_some(BG))
                .collect()
        })
        .collect();
    // `screen=audit|drop|relabel` (with `margin=` bits, `warm=` rows and optionally `ownz=` sd): the learn-time label screen. Every row it
    // could compare goes to screen_flags.tsv (row = index in the training rows read above), so scripts/screen_report.py
    // can score any margin from one audit run.
    let screen = args
        .iter()
        .find_map(|a| a.strip_prefix("screen="))
        .map(|mode| Screen {
            margin: kv("margin", 0.0),
            warm: kv("warm", YOUNG as f32) as usize,
            ignore: BG,
            own_z: args
                .iter()
                .any(|a| a.starts_with("ownz="))
                .then(|| kv("ownz", 0.0)),
            action: match mode {
                "audit" => ScreenAction::Audit,
                "drop" => ScreenAction::Drop,
                "relabel" => ScreenAction::Relabel,
                _ => panic!("screen= takes audit, drop or relabel"),
            },
        });
    let m = coco_learn_screened(cfg, &train, &tasks, 1, screen, |i, m| {
        let path = format!("{dir}memory_inc{}.bin", i + 1);
        m.export(&path).expect("export");
        println!(
            "task {}: {} keyframes -> {path} | {:.0}s",
            i + 1,
            m.keyframes(),
            t.elapsed().as_secs_f32()
        );
    });
    if let Some(sc) = screen {
        let path = format!("{dir}screen_flags.tsv");
        let mut out = String::from("row\tclaimed\tother\tsaved_bits\town_bits\town_z\tflagged\n");
        for f in &m.screened {
            out += &format!(
                "{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\n",
                f.row, f.claimed, f.other, f.saved_bits, f.own_bits, f.own_z, f.flagged as u8
            );
        }
        write_new(&path, out.as_bytes()).expect("write screen flags");
        let flagged = m.screened.iter().filter(|f| f.flagged).count();
        println!(
            "screen {:?} (margin {}, warm {}): {} of {} training rows compared, {} flagged -> {path}",
            sc.action,
            sc.margin,
            sc.warm,
            m.screened.len(),
            train.len(),
            flagged
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    /// Compare the cached and dense scores.
    fn fast_bits_match_dense() {
        let mut rng = Rng::new(3);
        let v = |rng: &mut Rng| -> Vec<f32> {
            (0..300)
                .map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32)
                .collect()
        };
        let pts: Vec<Vec<f32>> = (0..80).map(|_| v(&mut rng)).collect();
        let k = fit(0, pts, 6, 1.0, 0.0, &mut rng);
        for _ in 0..5 {
            let x = v(&mut rng);
            assert!(
                (k.bits(&x) - k.bits_fast(&x, dot8(&x, &x))).abs()
                    < 1e-3 * k.bits(&x).abs().max(1.0)
            );
        }
    }

    #[test]
    /// Compare binary input scoring with dense scoring.
    fn sparse_bits_match_dense() {
        let mut rng = Rng::new(7);
        let code = |rng: &mut Rng| -> Vec<f32> {
            (0..512)
                .map(|_| if rng.below(8) == 0 { 1.0 } else { 0.0 })
                .collect()
        };
        let pts: Vec<Vec<f32>> = (0..60).map(|_| code(&mut rng)).collect();
        let k = fit(0, pts, 4, 1.0, 0.0, &mut rng);
        for _ in 0..5 {
            let x = code(&mut rng);
            let h: Vec<u32> = (0..x.len() as u32)
                .filter(|&i| x[i as usize] > 0.5)
                .collect();
            assert!((k.bits(&x) - k.bits_idx(&h)).abs() < 1e-2 * k.bits(&x).abs().max(1.0));
        }
    }

    /// Two well-separated classes (axes 0 and 1) in 16 dimensions, with a little noise.
    ///
    /// # Arguments
    /// * `rng` - random source for the noise; `axis` - the class (0 or 1), whose axis gets the large value.
    ///
    /// # Returns
    /// A 16-d feature vector.
    /// Draw a compact group around a selected axis.
    fn blob(rng: &mut Rng, axis: usize) -> Vec<f32> {
        (0..16)
            .map(|i| {
                0.2 * ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
                    + if i == axis { 3.0 } else { 0.0 }
            })
            .collect()
    }

    /// A memory that has learned 60 rows (30 per class) of the two blobs.
    ///
    /// # Arguments
    /// * `screen` - the screen to set on the memory, or `None`.
    ///
    /// # Returns
    /// The memory and the random source, ready to draw more rows.
    /// Train two distinct classes for the screening checks.
    fn two_class_memory(screen: Option<Screen>) -> (Mem, Rng) {
        let cfg = Cfg {
            r: 2,
            z: 3.0,
            q: 4.0,
            one: false,
            fast: true,
            par: false,
            shrink: 300.0,
        };
        let mut m = Mem::new(cfg, 1);
        m.screen = screen;
        let mut rng = Rng::new(5);
        for i in 0..60 {
            let (x, l) = (blob(&mut rng, i % 2), i % 2);
            m.learn(&x, l);
        }
        (m, rng)
    }

    /// Screen settings for the tests: margin 0, warm 20, nothing ignored, no own-label rule.
    ///
    /// # Arguments
    /// * `action` - what the screen does with a flagged row.
    ///
    /// # Returns
    /// The `Screen`.
    /// Configure one action with fixed warmup and margin.
    fn screen(action: ScreenAction) -> Screen {
        Screen {
            margin: 0.0,
            warm: 20,
            ignore: usize::MAX,
            own_z: None,
            action,
        }
    }

    #[test]
    /// Flag a confident disagreement with a supplied label.
    fn screen_questions_a_row_the_memory_places_elsewhere() {
        let (m, mut rng) = two_class_memory(None);
        let s = screen(ScreenAction::Audit);
        let x = blob(&mut rng, 0); // a class-0 row ...
        let (other, saved) = m.compare(&x, 1, &s).expect("both labels are warm"); // ... claimed as class 1
        assert_eq!(other, 0);
        assert!(
            saved > 0.0,
            "the memory should save bits by moving it to class 0, saved {saved}"
        );
        let (_, saved_right) = m.compare(&x, 0, &s).expect("both labels are warm");
        assert!(
            saved_right < 0.0,
            "a correct label should not be questioned, saved {saved_right}"
        );
    }

    #[test]
    /// Delay screening until the class has enough data.
    fn screen_waits_for_the_claimed_label_to_warm_up() {
        let (m, mut rng) = two_class_memory(None);
        let s = Screen {
            warm: 1000,
            ..screen(ScreenAction::Audit)
        };
        assert!(m.compare(&blob(&mut rng, 0), 1, &s).is_none());
        let s = Screen {
            ignore: 1,
            ..screen(ScreenAction::Audit)
        };
        assert!(
            m.compare(&blob(&mut rng, 0), 1, &s).is_none(),
            "an ignored label is never screened"
        );
    }

    #[test]
    /// Check audit, exclusion and relabeling.
    fn learn_screened_follows_the_action() {
        for (action, learned, label_counts) in [
            (ScreenAction::Audit, true, [30, 31]),
            (ScreenAction::Drop, false, [30, 30]),
            (ScreenAction::Relabel, true, [31, 30]),
        ] {
            let (mut m, mut rng) = two_class_memory(Some(screen(action)));
            let x = blob(&mut rng, 0);
            assert_eq!(m.learn_screened(&x, 1, 7), learned, "{action:?}");
            assert_eq!([m.per_label[0], m.per_label[1]], label_counts, "{action:?}");
            assert_eq!(m.screened.len(), 1);
            assert!(m.screened[0].flagged && m.screened[0].row == 7 && m.screened[0].other == 0);
        }
    }

    #[test]
    /// Keep unscreened updates identical.
    fn no_screen_is_plain_learn() {
        let (mut a, mut rng) = two_class_memory(None);
        let (mut b, _) = two_class_memory(None);
        let x = blob(&mut rng, 0);
        a.learn(&x, 1);
        assert!(b.learn_screened(&x, 1, 0));
        assert_eq!(a.export_bytes(), b.export_bytes());
        assert!(b.screened.is_empty());
    }

    #[test]
    /// Require evidence from the claimed class for the outlier rule.
    fn own_outlier_rule_needs_a_row_unusual_for_its_label() {
        // a class-0 row claimed as class 1 sits far from class 1, so it is an outlier there; the same row claimed
        // correctly is not, and a threshold nobody reaches turns the flag off
        let s = Screen {
            own_z: Some(2.0),
            ..screen(ScreenAction::Audit)
        };
        let (mut m, mut rng) = two_class_memory(Some(s));
        for _ in 0..30 {
            let x = blob(&mut rng, 1);
            m.learn_screened(&x, 1, 0); // fills the running statistics of class 1
        }
        let x = blob(&mut rng, 0);
        m.learn_screened(&x, 1, 1);
        let f = m.screened.last().unwrap();
        assert!(f.own_z > 2.0 && f.flagged, "own_z {}", f.own_z);
        m.screen = Some(Screen {
            own_z: Some(1e9),
            ..s
        });
        let x = blob(&mut rng, 0);
        m.learn_screened(&x, 1, 2);
        assert!(!m.screened.last().unwrap().flagged);
    }
}

/// Refuse to overwrite an earlier run or follow a link into the source cache.
fn write_new(path: &str, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::File::create_new(path)?.write_all(data)
}
