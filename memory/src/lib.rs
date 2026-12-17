//! Keyframe memory over a frozen PCA object space.
//!
//! Authors: Atharva Keskar, Romit Basak, Darshan Kedari. Date: 2026-11-29. CS 7170 Advanced Perception.
//!
//! We adapted Atharva Keskar's Keyframe Learner for open-world detection. Each keyframe
//! models a group of crops from one class using a center, principal directions and variances.
//! The Python adapter in baselines/keyframe.py projects each crop into a shared PCA space.
//! The projection error adds the same cost to every class, so it can affect rejection
//! without changing which class wins.
//!
//! A task supplies labeled boxes for its new classes. With Growth::Dl, each class starts
//! with one keyframe. Examples that fail the routing gate wait in a pool. We add a keyframe
//! only when the bits saved on those examples exceed the cost of storing the new model.
//!
//! At the end of a task, sleep consolidates and freezes the new keyframes. Inference reads
//! the KFM2 state alone. The optional KFD1 file holds per-example coefficients for reconstruction.
//! See docs/memory.md for the scoring formula and examples of how to run the learner.

use std::collections::BTreeMap;
use std::io;

/// Members a keyframe needs before it fits directions and gets a routing gate.
pub const YOUNG: usize = 20;
/// Number of classes in M-OWODB.
pub const N_CLASSES: usize = 80;
const LN2: f32 = std::f32::consts::LN_2;

/// Seeded SplitMix64 generator for repeatable sampling and fitting.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    /// Seed the repeatable random stream used during fitting.
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    /// Next 64 random bits.
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// Uniform integer in 0..n.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Standard normal draw (Box-Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

/// How keyframes are created during learning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Growth {
    /// Pool rejected examples and test whether a new keyframe reduces total description length.
    Dl = 0,
    /// One keyframe per class: everything joins the class's first keyframe, and sleep keeps one patch per class.
    One = 1,
    /// Start a new keyframe immediately when the routing gate rejects an example.
    Gate = 2,
}

impl Growth {
    /// Parse "dl", "one" or "gate".
    pub fn parse(s: &str) -> Option<Growth> {
        match s {
            "dl" => Some(Growth::Dl),
            "one" => Some(Growth::One),
            "gate" => Some(Growth::Gate),
            _ => None,
        }
    }
    /// Validate the growth mode stored in a checkpoint.
    fn from_u32(v: u32) -> io::Result<Growth> {
        match v {
            0 => Ok(Growth::Dl),
            1 => Ok(Growth::One),
            2 => Ok(Growth::Gate),
            _ => Err(bad("unknown growth mode in state file")),
        }
    }
    /// Return the command-line spelling of this growth mode.
    pub fn name(self) -> &'static str {
        match self {
            Growth::Dl => "dl",
            Growth::One => "one",
            Growth::Gate => "gate",
        }
    }
}

/// Memory settings. `q` is the bits charged per stored number (16 = what an f16 costs), so description length matches storage.
#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    pub k: usize,
    pub r: usize,
    pub z: f32,
    pub q: f32,
    pub shrink: f32,
    pub growth: Growth,
    pub pool: usize,
}

impl Default for Cfg {
    /// Supply the library defaults before experiment overrides.
    fn default() -> Self {
        Cfg {
            k: 64,
            r: 16,
            z: 3.0,
            q: 16.0,
            shrink: 300.0,
            growth: Growth::Dl,
            pool: 40,
        }
    }
}

/// One keyframe: a patch of a class in object space.
#[derive(Clone, Debug)]
pub struct Kf {
    pub label: usize,
    pub mu: Vec<f32>,
    pub u: Vec<Vec<f32>>,    // unit, orthogonal directions
    pub lam: Vec<f32>,       // variance along each direction
    pub s2: f32,             // per-dimension variance off the patch
    pub logdet: f32,         // sum ln lam + (d - r) ln s2, cached
    pub raw: Vec<Vec<f32>>,  // members of an open keyframe, not yet compressed
    pub coef: Vec<Vec<f32>>, // compressed members (r numbers each); empty when the deltas were dropped
    pub ncoef: usize,        // number of compressed members, kept even when `coef` is dropped
    pub frozen: bool,
    /// Mean and standard deviation of the members' code lengths (bits) when the keyframe froze; NaN before that and in
    /// version-1 state files. The per-keyframe gate threshold rule reads them.
    pub cmean: f32,
    pub csd: f32,
    gate: f32,
    next_fit: usize,
    mu_sq: f32,
    umu: Vec<f32>,
}

impl Kf {
    /// Members represented by this keyframe.
    pub fn n(&self) -> usize {
        self.raw.len() + self.ncoef
    }
    /// Isotropic keyframe anchored at one example (used only by `Growth::Gate`).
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
            ncoef: 0,
            frozen: false,
            cmean: f32::NAN,
            csd: f32::NAN,
            gate: f32::INFINITY,
            next_fit: YOUNG,
            mu_sq: 0.0,
            umu: vec![],
        };
        k.logdet = x.len() as f32 * s2.ln();
        k.cache();
        k
    }
    /// Cache |mu|^2 and u_k . mu for `bits_fast`.
    fn cache(&mut self) {
        self.mu_sq = dot(&self.mu, &self.mu);
        self.umu = self.u.iter().map(|u| dot(u, &self.mu)).collect();
    }
    /// PPCA code length of x in bits, from cached dot products. `xx` = |x|^2.
    pub fn bits_fast(&self, x: &[f32], xx: f32) -> f32 {
        let mut res = xx - 2.0 * dot(x, &self.mu) + self.mu_sq;
        let mut quad = 0.0;
        for ((u, l), um) in self.u.iter().zip(&self.lam).zip(&self.umu) {
            let c = dot(u, x) - um;
            res -= c * c;
            quad += c * c / l;
        }
        0.5 * (quad + res.max(0.0) / self.s2 + self.logdet) / LN2
    }
    /// The same code length computed directly (reference for tests).
    pub fn bits(&self, x: &[f32]) -> f32 {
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
    /// Member points: compressed members rebuilt from their coefficients, then raw members.
    fn points(&self) -> Vec<Vec<f32>> {
        let mut p: Vec<Vec<f32>> = self
            .coef
            .iter()
            .map(|c| rebuild(&self.mu, &self.u, c))
            .collect();
        p.extend(self.raw.iter().cloned());
        p
    }
}

/// Anchor plus coefficients times directions.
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
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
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

/// Compute squared Euclidean distance between two feature vectors.
fn d2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Fit (anchor, top-r directions, variances) to points by subspace iteration on the delta covariance, with shrinkage.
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
    // about 10 members per direction, or the patch overfits and its gate rejects everything new
    let r = r.min(n / 10).min(d.saturating_sub(1));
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
    // shrinkage toward isotropic with `shrink` pseudo-points: in-sample PPCA overstates the variance along fitted
    // directions and understates it off them, so held-out points would look far costlier than members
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
        ncoef: 0,
        frozen: false,
        cmean: f32::NAN,
        csd: f32::NAN,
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

/// Bits to store a keyframe's own parameters: anchor (d), directions (r d), variances (r + 1), at q bits each.
pub fn model_bits(k: &Kf, q: f32) -> f64 {
    let (d, r) = (k.mu.len() as f64, k.u.len() as f64);
    q as f64 * (d + r * d + r + 1.0)
}

/// Bits to store one member x under keyframe k: its PPCA code length, which keyframe of the class it uses
/// (-log2 of the keyframe's share of the class), and its r coefficients at q bits each.
fn member_bits(k: &Kf, x: &[f32], n_k: usize, n_label: usize, q: f32) -> f64 {
    k.bits(x) as f64 - (n_k as f64 / n_label.max(1) as f64).log2() + q as f64 * k.u.len() as f64
}

/// Total description length of a keyframe and its members: model bits plus every member's bits.
fn total_bits(k: &Kf, q: f32, n_label: usize) -> f64 {
    let n = k.n();
    k.points()
        .iter()
        .map(|p| member_bits(k, p, n, n_label, q))
        .sum::<f64>()
        + model_bits(k, q)
}

/// How a keyframe came to exist, and the change in total bits that justified it (NaN when no test applies).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Made {
    /// The first keyframe a class gets in a task (always created).
    First,
    /// A pool candidate that passed the description-length test.
    Pool,
    /// One half of a sleep split that lowered total bits (logged once per split).
    Split,
    /// Created by the routing gate (`Growth::Gate` only).
    Gate,
}

/// One keyframe creation event.
#[derive(Clone, Copy, Debug)]
pub struct Creation {
    pub label: usize,
    pub made: Made,
    pub delta_bits: f64,
}

/// 2-means split of an open patch; Some(halves, change in bits) if both halves can hold a patch and total bits drop.
fn split_patch(k: &Kf, cfg: Cfg, n_label: usize, rng: &mut Rng) -> Option<(Kf, Kf, f64)> {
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
    let delta = total_bits(&x, cfg.q, n_label) + total_bits(&y, cfg.q, n_label)
        - total_bits(k, cfg.q, n_label);
    (delta < 0.0).then_some((x, y, delta))
}

/// One class's sleep over its open keyframes: fold small ones into big ones, split and merge while total bits drop,
/// then compress members to coefficients and freeze. Returns the keyframes, merges done and split events.
fn sleep_label(
    kfs: Vec<Kf>,
    cfg: Cfg,
    n_label: usize,
    seed: u64,
) -> (Vec<Kf>, usize, Vec<Creation>) {
    let mut rng = Rng::new(seed);
    let label = kfs[0].label;
    let mut made = vec![];
    let one = cfg.growth == Growth::One;
    let mut kfs: Vec<Kf> = if one {
        vec![fit(
            label,
            kfs.iter().flat_map(|k| k.points()).collect(),
            cfg.r,
            cfg.z,
            cfg.shrink,
            &mut rng,
        )]
    } else {
        // keyframes too small to hold a patch are folded into their nearest big one before splitting and merging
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
    let mut merged = 0;
    if !one {
        // split, the dual of merge: try 2-means on each patch, keep the halves if total bits drop
        let mut todo = kfs;
        kfs = vec![];
        while let Some(k) = todo.pop() {
            match split_patch(&k, cfg, n_label, &mut rng) {
                Some((x, y, delta)) => {
                    made.push(Creation {
                        label,
                        made: Made::Split,
                        delta_bits: delta,
                    });
                    todo.push(x);
                    todo.push(y);
                }
                None => kfs.push(k),
            }
        }
        loop {
            // merge each keyframe with its nearest anchor when total bits drop
            let mut pairs: Vec<(f32, usize, usize)> = (0..kfs.len())
                .filter_map(|a| {
                    (0..kfs.len())
                        .filter(|&b| b != a)
                        .map(|b| (d2(&kfs[a].mu, &kfs[b].mu), a.min(b), a.max(b)))
                        .min_by(|x, y| x.0.total_cmp(&y.0))
                })
                .collect();
            pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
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
                let m = fit(label, pts, cfg.r, cfg.z, cfg.shrink, &mut rng);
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
    }
    for k in kfs.iter_mut() {
        // code-length statistics of the members, kept with the frozen keyframe for the gate threshold rule
        let c: Vec<f32> = k.points().iter().map(|p| k.bits(p)).collect();
        let m = c.iter().sum::<f32>() / c.len().max(1) as f32;
        k.cmean = m;
        k.csd = (c.iter().map(|v| (v - m).powi(2)).sum::<f32>() / c.len().max(1) as f32)
            .sqrt()
            .max(1e-3);
        let raw = std::mem::take(&mut k.raw);
        let (mu, u) = (&k.mu, &k.u);
        k.coef.extend(raw.iter().map(|p| {
            u.iter()
                .map(|u| {
                    u.iter()
                        .zip(p.iter().zip(mu))
                        .map(|(u, (a, b))| u * (a - b))
                        .sum()
                })
                .collect::<Vec<f32>>()
        }));
        k.ncoef += raw.len();
        k.frozen = true;
    }
    (kfs, merged, made)
}

/// Counts reported after each task.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub pframes: usize,
    pub pooled: usize,
    pub pool_tests: usize,
    pub pool_accepted: usize,
    pub first: usize,
    pub splits: usize,
    pub merged: usize,
    pub gate_made: usize,
}

/// One task's learning data: the classes it may contain and its rows (label, K numbers).
pub struct Task {
    pub allowed: Vec<usize>,
    pub rows: Vec<(usize, Vec<f32>)>,
}

/// The keyframe memory.
pub struct Mem {
    pub cfg: Cfg,
    pub kfs: Vec<Kf>,
    pub per_label: Vec<usize>,
    pub s2_off: f32, // per-dimension variance of the part of a row the object space drops
    pub d_off: usize, // number of dropped dimensions (feature dim - K)
    s2_young: (f32, u64),
    pool: BTreeMap<usize, Vec<Vec<f32>>>,
    rng: Rng,
    pub log: Vec<Creation>,
    pub stats: Stats,
}

impl Mem {
    /// Empty memory.
    pub fn new(cfg: Cfg, s2_off: f32, d_off: usize, seed: u64) -> Self {
        Mem {
            cfg,
            kfs: vec![],
            per_label: vec![0; N_CLASSES],
            s2_off,
            d_off,
            s2_young: (0.05, 1),
            pool: BTreeMap::new(),
            rng: Rng::new(seed ^ 0x3A_F01D),
            log: vec![],
            stats: Stats::default(),
        }
    }

    /// Code length of x under keyframe j plus -log2 of its share of its class (how scoring and routing rank keyframes).
    fn cost_h(&self, j: usize, x: &[f32], xx: f32) -> f32 {
        let k = &self.kfs[j];
        k.bits_fast(x, xx) - (k.n() as f32 / self.per_label[k.label].max(1) as f32).log2()
    }

    /// Open (unfrozen) keyframes of a class.
    fn open(&self, label: usize) -> Vec<usize> {
        (0..self.kfs.len())
            .filter(|&j| self.kfs[j].label == label && !self.kfs[j].frozen)
            .collect()
    }

    /// The cheapest open keyframe of a class for x.
    fn best_open(&self, label: usize, x: &[f32]) -> Option<usize> {
        let xx = dot(x, x);
        self.open(label)
            .into_iter()
            .map(|j| (j, self.cost_h(j, x, xx)))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|p| p.0)
    }

    /// Add x as a raw member of open keyframe j, refitting when its member count doubles.
    fn join(&mut self, j: usize, x: Vec<f32>) {
        let k = &self.kfs[j];
        if k.n() >= YOUNG {
            // running per-dimension spread of P-frames, for new isotropic keyframes (Growth::Gate only)
            let dv = d2(&x, &k.mu) / x.len() as f32;
            let (m, c) = self.s2_young;
            self.s2_young = (m + (dv - m) / (c + 1) as f32, c + 1);
        }
        self.kfs[j].raw.push(x);
        self.stats.pframes += 1;
        if self.kfs[j].n() >= self.kfs[j].next_fit {
            let k = self.kfs.swap_remove(j);
            let f = fit(
                k.label,
                k.points(),
                self.cfg.r,
                self.cfg.z,
                self.cfg.shrink,
                &mut self.rng,
            );
            self.kfs.push(f);
        }
    }

    /// Learn one labelled row.
    pub fn learn(&mut self, x: &[f32], label: usize) {
        assert!(label < N_CLASSES, "label {label} out of range");
        assert_eq!(
            x.len(),
            self.cfg.k,
            "row has {} numbers, memory expects K = {}",
            x.len(),
            self.cfg.k
        );
        self.per_label[label] += 1;
        let best = self.best_open(label, x);
        let within = |m: &Mem, j: usize| m.kfs[j].bits(x) <= m.kfs[j].gate;
        match (self.cfg.growth, best) {
            (Growth::Gate, Some(j)) if within(self, j) => self.join(j, x.to_vec()),
            (Growth::Gate, _) => {
                self.kfs.push(Kf::new(x, label, self.s2_young.0.max(1e-3)));
                self.log.push(Creation {
                    label,
                    made: Made::Gate,
                    delta_bits: f64::NAN,
                });
                self.stats.gate_made += 1;
            }
            (Growth::One, Some(j)) => self.join(j, x.to_vec()),
            (Growth::Dl, Some(j)) if within(self, j) => self.join(j, x.to_vec()),
            _ => {
                // no open keyframe yet, or the routing gate says x is not explained: wait in the class's pool
                let p = self.pool.entry(label).or_default();
                p.push(x.to_vec());
                self.stats.pooled += 1;
                if p.len() >= self.cfg.pool {
                    self.resolve_pool(label);
                }
            }
        }
    }

    /// Change in total bits if a candidate keyframe fitted to `pts` were added beside the class's open keyframes:
    /// model bits of the candidate + sum over pts of (bits under the candidate - bits under the best open keyframe).
    pub fn pool_delta(&self, cand: &Kf, pts: &[Vec<f32>], open: &[usize]) -> f64 {
        let (q, label) = (self.cfg.q, cand.label);
        let n_label = self.per_label[label];
        let mut delta = model_bits(cand, q);
        for x in pts {
            let with = member_bits(cand, x, pts.len(), n_label, q);
            let without = open
                .iter()
                .map(|&j| member_bits(&self.kfs[j], x, self.kfs[j].n(), n_label, q))
                .fold(f64::INFINITY, f64::min);
            delta += with - without;
        }
        delta
    }

    /// Decide what happens to a class's pool: the first keyframe of the class in this task, a new keyframe if the
    /// description-length test passes, or P-frames of the best open keyframes if it fails.
    fn resolve_pool(&mut self, label: usize) {
        let pts = match self.pool.remove(&label) {
            Some(p) if !p.is_empty() => p,
            _ => return,
        };
        // Frozen keyframes cannot accept new members, so each task needs its own first fit.
        let open = self.open(label);
        if open.is_empty() {
            let k = fit(
                label,
                pts,
                self.cfg.r,
                self.cfg.z,
                self.cfg.shrink,
                &mut self.rng,
            );
            self.kfs.push(k);
            self.log.push(Creation {
                label,
                made: Made::First,
                delta_bits: f64::NAN,
            });
            self.stats.first += 1;
            return;
        }
        // Keep the candidate only if the savings on the pool cover its storage cost.
        if self.cfg.growth == Growth::Dl {
            let cand = fit(
                label,
                pts.clone(),
                self.cfg.r,
                self.cfg.z,
                self.cfg.shrink,
                &mut self.rng,
            );
            let delta = self.pool_delta(&cand, &pts, &open);
            self.stats.pool_tests += 1;
            if delta < 0.0 {
                self.kfs.push(cand);
                self.log.push(Creation {
                    label,
                    made: Made::Pool,
                    delta_bits: delta,
                });
                self.stats.pool_accepted += 1;
                return;
            }
        }
        // Without a new keyframe, route each pooled example to its best open match.
        for x in pts {
            let j = self
                .best_open(label, &x)
                .expect("class has an open keyframe");
            self.join(j, x);
        }
    }

    /// Learn a whole task: check every label is allowed, shuffle, learn each row, resolve pools, then sleep.
    pub fn learn_task(&mut self, task: &Task) -> io::Result<()> {
        if let Some((l, _)) = task.rows.iter().find(|(l, _)| !task.allowed.contains(l)) {
            return Err(bad(&format!("label {l} is not one of this task's classes")));
        }
        let mut order: Vec<usize> = (0..task.rows.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, self.rng.below(i + 1));
        }
        for i in order {
            let (l, x) = &task.rows[i];
            self.learn(x, *l);
        }
        let labels: Vec<usize> = self.pool.keys().copied().collect();
        for l in labels {
            self.resolve_pool(l);
        }
        self.sleep();
        Ok(())
    }

    /// Sleep every class's open keyframes on its own thread; frozen keyframes are set aside first and never touched.
    pub fn sleep(&mut self) {
        let cfg = self.cfg;
        let (frozen, open): (Vec<Kf>, Vec<Kf>) = std::mem::take(&mut self.kfs)
            .into_iter()
            .partition(|k| k.frozen);
        let mut groups: BTreeMap<usize, Vec<Kf>> = BTreeMap::new();
        for k in open {
            groups.entry(k.label).or_default().push(k);
        }
        let jobs: Vec<(Vec<Kf>, usize, u64)> = groups
            .into_values()
            .map(|g| {
                let n_label = self.per_label[g[0].label];
                (g, n_label, self.rng.next())
            })
            .collect();
        let done: Vec<(Vec<Kf>, usize, Vec<Creation>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = jobs
                .into_iter()
                .map(|(g, n_label, seed)| sc.spawn(move || sleep_label(g, cfg, n_label, seed)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        self.kfs = frozen;
        for (kfs, merged, made) in done {
            self.stats.merged += merged;
            self.stats.splits += made.len();
            self.log.extend(made);
            self.kfs.extend(kfs);
        }
    }

    /// Bits of the part of a row the object space drops (`e` = its squared length), the same for every keyframe.
    pub fn off_bits(&self, e: f32) -> f32 {
        if self.d_off == 0 {
            return 0.0;
        }
        0.5 * (e.max(0.0) / self.s2_off + self.d_off as f32 * self.s2_off.ln()) / LN2
    }

    /// Scores of rows laid out as K numbers plus the dropped squared length: per class, minus the bits of the cheapest
    /// keyframe (code length + share of the class + dropped part); -inf for classes with no keyframe. `threads` >= 1.
    pub fn score(&self, rows: &[f32], threads: usize) -> Vec<f32> {
        self.score_z(rows, threads).0
    }

    /// `score` plus, per class, the gate z-score of its best-fitting keyframe: max over the class's keyframes of
    /// -(bits - cmean) / csd, using in-space code length only (no share or dropped-part term). Above about -3 means
    /// the row sits inside some keyframe's usual range. NaN when the keyframes carry no statistics (version-1 state).
    pub fn score_z(&self, rows: &[f32], threads: usize) -> (Vec<f32>, Vec<f32>) {
        let k1 = self.cfg.k + 1;
        assert_eq!(rows.len() % k1, 0, "query rows must have K + 1 numbers");
        let n = rows.len() / k1;
        // The cost of choosing a keyframe within its class is the same for every query.
        let prior: Vec<f32> = self
            .kfs
            .iter()
            .map(|k| -(k.n() as f32 / self.per_label[k.label].max(1) as f32).log2())
            .collect();
        // Give each worker the same disjoint range of rows in both output arrays.
        let mut out = vec![f32::NEG_INFINITY; n * N_CLASSES];
        let mut zout = vec![f32::NEG_INFINITY; n * N_CLASSES];
        let per = n.div_ceil(threads.max(1)).max(1);
        std::thread::scope(|sc| {
            for (ci, (chunk, zchunk)) in out
                .chunks_mut(per * N_CLASSES)
                .zip(zout.chunks_mut(per * N_CLASSES))
                .enumerate()
            {
                let prior = &prior;
                sc.spawn(move || {
                    for (i, (o, zo)) in chunk
                        .chunks_mut(N_CLASSES)
                        .zip(zchunk.chunks_mut(N_CLASSES))
                        .enumerate()
                    {
                        let row = &rows[(ci * per + i) * k1..(ci * per + i + 1) * k1];
                        let (x, e) = (&row[..k1 - 1], row[k1 - 1]);
                        let xx = dot(x, x);
                        // The cheapest encoding and the highest gate z-score can come from different keyframes.
                        let mut best = [f32::INFINITY; N_CLASSES];
                        for (k, p) in self.kfs.iter().zip(prior) {
                            let bits = k.bits_fast(x, xx);
                            let c = bits + p;
                            if c < best[k.label] {
                                best[k.label] = c;
                            }
                            let z = -(bits - k.cmean) / k.csd;
                            if z.is_nan() {
                                zo[k.label] = f32::NAN;
                            } else if z > zo[k.label] {
                                zo[k.label] = z;
                            }
                        }
                        // Projection error adds the same cost to every class for this query.
                        let off = self.off_bits(e);
                        for (o, b) in o.iter_mut().zip(best) {
                            *o = if b.is_finite() {
                                -(b + off)
                            } else {
                                f32::NEG_INFINITY
                            };
                        }
                    }
                });
            }
        });
        (out, zout)
    }

    /// Pseudo-examples drawn from the keyframes' own probabilistic-PCA models: `per_class` rows for every class that has
    /// keyframes, shared among its keyframes by their member counts (at least one each). Each row is the anchor plus a
    /// normal draw along every direction (variance lam) and off the patch (variance s2). Reads only the keyframes, so a
    /// memory whose deltas were dropped samples the same rows. Deterministic for a seed.
    pub fn sample(&self, per_class: usize, seed: u64) -> Vec<(usize, Vec<f32>)> {
        let mut rng = Rng::new(seed);
        let mut out = vec![];
        let mut labels: Vec<usize> = self.kfs.iter().map(|k| k.label).collect();
        labels.sort();
        labels.dedup();
        for l in labels {
            let ks: Vec<&Kf> = self.kfs.iter().filter(|k| k.label == l).collect();
            let total: usize = ks.iter().map(|k| k.n().max(1)).sum();
            for k in ks {
                let n = ((per_class * k.n().max(1)) as f64 / total as f64)
                    .round()
                    .max(1.0) as usize;
                for _ in 0..n {
                    // off-patch noise, with its part along the directions removed, then the directions' own draws
                    let mut x: Vec<f32> = (0..k.mu.len())
                        .map(|_| rng.normal() * k.s2.sqrt())
                        .collect();
                    for u in &k.u {
                        let c = dot(u, &x);
                        x.iter_mut().zip(u).for_each(|(a, b)| *a -= c * b);
                    }
                    for (u, lam) in k.u.iter().zip(&k.lam) {
                        let c = rng.normal() * lam.sqrt();
                        x.iter_mut().zip(u).for_each(|(a, b)| *a += c * b);
                    }
                    x.iter_mut().zip(&k.mu).for_each(|(a, b)| *a += b);
                    out.push((l, x));
                }
            }
        }
        out
    }

    /// Stored-number counts: (keyframes, total directions, compressed members' coefficient count).
    pub fn sizes(&self) -> (usize, usize, usize) {
        let dirs = self.kfs.iter().map(|k| k.u.len()).sum();
        let deltas = self.kfs.iter().map(|k| k.ncoef * k.u.len()).sum();
        (self.kfs.len(), dirs, deltas)
    }

    // ---------------------------------------------------------------------------------------------------------------
    // State files. KFM2: header, then one fixed-layout record per keyframe (see `record_bytes`). KFD1: the deltas.
    // ---------------------------------------------------------------------------------------------------------------

    /// The saved bytes of one keyframe: label, r, compressed-member count, s2, logdet, anchor, variances, directions.
    pub fn record_bytes(k: &Kf) -> Vec<u8> {
        let mut b = vec![];
        put_u32(&mut b, k.label as u32);
        put_u32(&mut b, k.u.len() as u32);
        put_u64(&mut b, k.ncoef as u64);
        put_f32s(&mut b, &[k.s2, k.logdet, k.cmean, k.csd]);
        put_f32s(&mut b, &k.mu);
        put_f32s(&mut b, &k.lam);
        for u in &k.u {
            put_f32s(&mut b, u);
        }
        b
    }

    /// The whole memory as KFM2 bytes. Only a memory between tasks (all keyframes frozen, pools empty) can be saved.
    pub fn state_bytes(&self) -> io::Result<Vec<u8>> {
        if self.kfs.iter().any(|k| !k.frozen) || self.pool.values().any(|p| !p.is_empty()) {
            return Err(bad(
                "only a memory between tasks (after sleep) can be saved",
            ));
        }
        let mut b = b"KFM2".to_vec();
        put_u32(&mut b, 2);
        let c = self.cfg;
        put_u32(&mut b, c.k as u32);
        put_u32(&mut b, c.r as u32);
        put_f32s(&mut b, &[c.z, c.q, c.shrink]);
        put_u32(&mut b, c.growth as u32);
        put_u32(&mut b, c.pool as u32);
        put_f32s(&mut b, &[self.s2_off]);
        put_u32(&mut b, self.d_off as u32);
        put_f32s(&mut b, &[self.s2_young.0]);
        put_u64(&mut b, self.s2_young.1);
        put_u64(&mut b, self.rng.0);
        put_u32(&mut b, self.per_label.len() as u32);
        for &n in &self.per_label {
            put_u64(&mut b, n as u64);
        }
        put_u32(&mut b, self.kfs.len() as u32);
        for k in &self.kfs {
            b.extend(Mem::record_bytes(k));
        }
        Ok(b)
    }

    /// Read a memory from KFM2 bytes. Every keyframe comes back frozen, without its deltas.
    pub fn from_state_bytes(bytes: &[u8]) -> io::Result<Mem> {
        let mut r = Reader { b: bytes, pos: 0 };
        if r.take(4)? != b"KFM2" {
            return Err(bad("not a KFM2 state file"));
        }
        let version = r.u32()?;
        if version != 1 && version != 2 {
            return Err(bad("unsupported KFM2 version"));
        }
        let k = r.u32()? as usize;
        let rr = r.u32()? as usize;
        let (z, q, shrink) = (r.f32()?, r.f32()?, r.f32()?);
        let growth = Growth::from_u32(r.u32()?)?;
        let pool = r.u32()? as usize;
        let cfg = Cfg {
            k,
            r: rr,
            z,
            q,
            shrink,
            growth,
            pool,
        };
        let s2_off = r.f32()?;
        let d_off = r.u32()? as usize;
        let s2y = (r.f32()?, r.u64()?);
        let rng = Rng(r.u64()?);
        let nl = r.u32()? as usize;
        let per_label = (0..nl)
            .map(|_| r.u64().map(|v| v as usize))
            .collect::<io::Result<Vec<usize>>>()?;
        let nk = r.u32()? as usize;
        let mut kfs = Vec::with_capacity(nk);
        for _ in 0..nk {
            let label = r.u32()? as usize;
            let nr = r.u32()? as usize;
            let ncoef = r.u64()? as usize;
            let (s2, logdet) = (r.f32()?, r.f32()?);
            // version 1 has no code-length statistics
            let (cmean, csd) = if version >= 2 {
                (r.f32()?, r.f32()?)
            } else {
                (f32::NAN, f32::NAN)
            };
            let mu = r.f32s(k)?;
            let lam = r.f32s(nr)?;
            let u = (0..nr)
                .map(|_| r.f32s(k))
                .collect::<io::Result<Vec<Vec<f32>>>>()?;
            let mut kf = Kf {
                label,
                mu,
                u,
                lam,
                s2,
                logdet,
                raw: vec![],
                coef: vec![],
                ncoef,
                frozen: true,
                cmean,
                csd,
                gate: f32::INFINITY,
                next_fit: usize::MAX,
                mu_sq: 0.0,
                umu: vec![],
            };
            kf.cache();
            kfs.push(kf);
        }
        if r.pos != bytes.len() {
            return Err(bad("trailing bytes in KFM2 state file"));
        }
        Ok(Mem {
            cfg,
            kfs,
            per_label,
            s2_off,
            d_off,
            s2_young: s2y,
            pool: BTreeMap::new(),
            rng,
            log: vec![],
            stats: Stats::default(),
        })
    }

    /// The deltas (compressed members' coefficients) as KFD1 bytes, in keyframe order.
    pub fn deltas_bytes(&self) -> Vec<u8> {
        let mut b = b"KFD1".to_vec();
        put_u32(&mut b, self.kfs.len() as u32);
        for k in &self.kfs {
            put_u64(&mut b, k.coef.len() as u64);
            put_u32(&mut b, k.u.len() as u32);
            for c in &k.coef {
                put_f32s(&mut b, c);
            }
        }
        b
    }

    /// Attach deltas read from KFD1 bytes (they must match the keyframes; inference never uses them).
    pub fn load_deltas(&mut self, bytes: &[u8]) -> io::Result<()> {
        let mut r = Reader { b: bytes, pos: 0 };
        if r.take(4)? != b"KFD1" || r.u32()? as usize != self.kfs.len() {
            return Err(bad("deltas file does not match this memory"));
        }
        for k in self.kfs.iter_mut() {
            let n = r.u64()? as usize;
            let nr = r.u32()? as usize;
            if nr != k.u.len() {
                return Err(bad("deltas file does not match this memory"));
            }
            k.coef = (0..n)
                .map(|_| r.f32s(nr))
                .collect::<io::Result<Vec<Vec<f32>>>>()?;
        }
        Ok(())
    }
}

// -------------------------------------------------------------------------------------------------------------------
// Input files written by baselines/keyframe.py.
// TSK1: magic, n rows (u64), K (u32), number of allowed classes (u32), the allowed classes (u32 each),
//       then per row: label (u32) and K numbers (f32).
// QRY1: magic, n rows (u64), K (u32), then per row K numbers and the dropped squared length (f32).
// -------------------------------------------------------------------------------------------------------------------

/// Parse a TSK1 task file; fails if any row's label is not among the task's allowed classes.
pub fn parse_task(bytes: &[u8]) -> io::Result<(usize, Task)> {
    let mut r = Reader { b: bytes, pos: 0 };
    if r.take(4)? != b"TSK1" {
        return Err(bad("not a TSK1 task file"));
    }
    let n = r.u64()? as usize;
    let k = r.u32()? as usize;
    let na = r.u32()? as usize;
    let allowed = (0..na)
        .map(|_| r.u32().map(|v| v as usize))
        .collect::<io::Result<Vec<usize>>>()?;
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let l = r.u32()? as usize;
        if !allowed.contains(&l) {
            return Err(bad(&format!("label {l} is not one of this task's classes")));
        }
        rows.push((l, r.f32s(k)?));
    }
    if r.pos != bytes.len() {
        return Err(bad("trailing bytes in TSK1 task file"));
    }
    Ok((k, Task { allowed, rows }))
}

/// Parse a QRY1 query file into (K, rows of K + 1 numbers, flattened).
pub fn parse_queries(bytes: &[u8]) -> io::Result<(usize, Vec<f32>)> {
    let mut r = Reader { b: bytes, pos: 0 };
    if r.take(4)? != b"QRY1" {
        return Err(bad("not a QRY1 query file"));
    }
    let n = r.u64()? as usize;
    let k = r.u32()? as usize;
    let rows = r.f32s(n * (k + 1))?;
    if r.pos != bytes.len() {
        return Err(bad("trailing bytes in QRY1 query file"));
    }
    Ok((k, rows))
}

/// Report a malformed binary input as an I/O error.
fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Append a little-endian field or class identifier.
fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend(v.to_le_bytes());
}

/// Append a little-endian count or random state.
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend(v.to_le_bytes());
}

/// Serialize model parameters as little-endian floats.
fn put_f32s(b: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        b.extend(x.to_le_bytes());
    }
}

/// Little-endian reader over a byte slice.
struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    /// Advance the cursor only when the requested bytes are available.
    fn take(&mut self, n: usize) -> io::Result<&[u8]> {
        if self.pos + n > self.b.len() {
            return Err(bad("file ends early"));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    /// Read a 32-bit unsigned field.
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    /// Read a 64-bit unsigned field.
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    /// Read a single floating-point parameter.
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    /// Read a vector with the specified number of parameters.
    fn f32s(&mut self, n: usize) -> io::Result<Vec<f32>> {
        Ok(self
            .take(4 * n)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

#[cfg(test)]
mod tests;
