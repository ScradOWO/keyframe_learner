//! L2: objects and kinds of things, from pixels, without labels.
//!
//! Segmentation by common fate, on L1's innate vision (`l1::see`):
//! - A moving patch (matched, displacement != 0) inherits the track label that most of its source window
//!   (the patches it came from, by overlap) carried last frame.
//! - Moving patches with no labeled source are born as new tracks: 4-connected components of patches with
//!   the same motion symbol ("neighbors that move together are one thing").
//! - A patch that does not move keeps its label, unless its track moved this frame (then it was left behind).
//!   Things that never move never get a label: static things cannot segment by motion (known limit).
//!
//! Behavior per track, accumulated over its lifetime. "Self" is L1's estimate (argmax of the
//! controllability trace before the step); "contact" = the track's last-frame footprint is within one
//! patch (Chebyshev) of it. Features: mean L1 trace over the track's patches, fraction of frames moving,
//! P(move | no contact), P(move | contact), both Laplace (k+1)/(n+2).
//!
//! Kinds: k-means (k-means++ init, RESTARTS restarts) on z-scored features, k in 2..=KMAX by maximum mean
//! silhouette. (BIC on hard k-means was dropped before any L2 run: it splits a Gaussian blob of n_j points
//! whenever ~0.64 n_j > d ln n.) k = 1 is never chosen. Nothing names self, pushable or autonomous. Ground truth is used only to score. Settings below were fixed before any L2 result was seen.

use crate::l1::{self, Mode, NP, P, Vis, overlaps};
use crate::pixel::{CELL, N_OBJECTS, PX, Truth};
use crate::stats;
use keyframe::model::Rng;

const MIN_LIFE: usize = 20; // tracks alive fewer frames are fragments: counted, not clustered
const KMAX: usize = 6;
const RESTARTS: usize = 10;
const ITERS: usize = 100;
const KINDS: [&str; 5] = ["body", "block", "distractor", "static item", "background"];

pub fn moving(d: Option<(isize, isize)>) -> bool {
    matches!(d, Some(v) if v != (0, 0))
}

fn source(p: usize, (dx, dy): (isize, isize)) -> impl Iterator<Item = (usize, f32)> {
    overlaps((p % NP * P) as isize - dx, (p / NP * P) as isize - dy)
}

/// One frame of segmentation. `labels` are last frame's; returns this frame's labels and the moved tracks.
/// A moving patch may inherit only labels for which `inherit` holds (L2b: no takeover by ghost tracks).
pub fn segment(labels: &[Option<usize>], vis: &Vis, next_id: &mut usize, inherit: impl Fn(usize) -> bool) -> (Vec<Option<usize>>, Vec<usize>) {
    let mut new = vec![None; NP * NP];
    let mut moved = Vec::new();
    for p in 0..NP * NP {
        let Some(d) = vis.d[p].filter(|_| moving(vis.d[p])) else { continue };
        let mut w: Vec<(usize, f32)> = Vec::new();
        for (q, wq) in source(p, d) {
            if let Some(k) = labels[q].filter(|&k| inherit(k)) {
                match w.iter_mut().find(|e| e.0 == k) {
                    Some(e) => e.1 += wq,
                    None => w.push((k, wq)),
                }
            }
        }
        // Heaviest source label; ties go to the lower id.
        if let Some(&(k, _)) = w.iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))) {
            new[p] = Some(k);
            moved.push(k);
        }
    }
    for p in 0..NP * NP {
        if new[p].is_some() || !moving(vis.d[p]) {
            continue;
        }
        // Birth: flood fill over unlabeled moving 4-neighbors with the same symbol.
        let k = *next_id;
        *next_id += 1;
        moved.push(k);
        let mut stack = vec![p];
        new[p] = Some(k);
        while let Some(q) = stack.pop() {
            let (x, y) = ((q % NP) as isize, (q / NP) as isize);
            for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                if nx < 0 || ny < 0 || nx >= NP as isize || ny >= NP as isize {
                    continue;
                }
                let n = ny as usize * NP + nx as usize;
                if new[n].is_none() && moving(vis.d[n]) && vis.sym[n] == vis.sym[p] {
                    new[n] = Some(k);
                    stack.push(n);
                }
            }
        }
    }
    moved.sort();
    moved.dedup();
    for p in 0..NP * NP {
        if new[p].is_none() && !moving(vis.d[p]) {
            new[p] = labels[p].filter(|k| moved.binary_search(k).is_err());
        }
    }
    (new, moved)
}

#[derive(Clone, Default)]
pub struct Track {
    pub frames: usize,
    pub moved: usize,
    pub contact: usize,
    pub contact_moved: usize,
    pub free: usize,
    pub free_moved: usize,
    pub trace: f64,
    pub color: [f64; 3],
    pub owner: Vec<usize>, // memberships per true id + 1 (index 0 = background); scoring only
    // L2b tracker state (learner side, no ground truth).
    pub missed: usize,                  // consecutive frames without motion or appearance support
    pub dead: bool,                     // killed: labels removed, never inherited again
    pub(crate) v: (isize, isize),                // px displacement in the last supported frame (0 if it was still)
    pub(crate) off: (isize, isize),              // sub-patch remainder of carried motion
    pub(crate) tmpl: Vec<(usize, Vec<f32>)>,     // footprint pixels (brightness-normalized) at the last supported frame
    /// L4 (src/l4.rs): directed contacts / moves on contact, by context [beyond free, beyond occupied]. Set by L4 only.
    pub dctx: [(usize, usize); 2],
}

impl Track {
    pub fn feats(&self) -> Vec<f32> {
        let rate = |k: usize, n: usize| (k as f32 + 1.0) / (n as f32 + 2.0);
        vec![(self.trace / self.frames as f64) as f32, self.moved as f32 / self.frames as f32, rate(self.free_moved, self.free), rate(self.contact_moved, self.contact)]
    }
    fn color(&self) -> Vec<f32> {
        self.color.iter().map(|&c| (c / self.frames as f64) as f32).collect()
    }
    /// Majority true id (-1 = background) and the fraction of memberships it holds.
    pub fn majority(&self) -> (i8, f32) {
        let (i, &n) = self.owner.iter().enumerate().max_by_key(|&(i, &n)| (n, std::cmp::Reverse(i))).unwrap();
        (i as i8 - 1, n as f32 / self.owner.iter().sum::<usize>().max(1) as f32)
    }
}

/// Per patch, the true id holding most of its pixels (ties go to the lower id, background first).
pub fn patch_owners(t: &Truth) -> Vec<i8> {
    let ids = t.ids();
    (0..NP * NP)
        .map(|p| {
            let mut c = [0usize; N_OBJECTS + 1];
            for y in 0..P {
                for x in 0..P {
                    c[(ids[(p / NP * P + y) * PX + p % NP * P + x] + 1) as usize] += 1;
                }
            }
            (0..c.len()).max_by_key(|&i| (c[i], std::cmp::Reverse(i))).unwrap() as i8 - 1
        })
        .collect()
}

// L2b settings, fixed before any L2b result was seen.
pub const CARRY_N: usize = 2; // carry an unsupported track by its last velocity for up to N frames; inheritable while missed <= N
pub const KILL_M: usize = 5; // kill a track after M consecutive unsupported frames
const APPEAR_MIN: f32 = 0.5; // appearance support: at least this fraction of template pixels agree (l1::VOTE_TOL)

fn patch_px(f: &[f32], p: usize) -> Vec<f32> {
    (0..P).flat_map(|y| { let i = ((p / NP * P + y) * PX + p % NP * P) * 3; f[i..i + P * 3].to_vec() }).collect()
}

/// Does the frame still show the track's template where it was last seen?
fn appears(tmpl: &[(usize, Vec<f32>)], f: &[f32]) -> bool {
    let (mut ok, mut n) = (0usize, 0usize);
    for (p, px) in tmpl {
        for (a, b) in patch_px(f, *p).chunks(3).zip(px.chunks(3)) {
            ok += (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>() < l1::VOTE_TOL) as usize;
            n += 1;
        }
    }
    n > 0 && ok as f32 >= APPEAR_MIN * n as f32
}

#[derive(Clone, Default)]
pub struct Tracker {
    pub labels: Vec<Option<usize>>,
    pub tracks: Vec<Track>,
    pub cover: Vec<(i8, Option<usize>)>, // per frame and true object: (its id, track at its home patch)
    /// Post-hoc L3 `directed` contact: Some(aim) = contact only with the patch "me" walks into (None if no-op).
    /// None (L2 default) = within one patch of "me".
    pub aim: Option<Option<usize>>,
}

impl Tracker {
    pub fn new() -> Self {
        Tracker { labels: vec![None; NP * NP], ..Default::default() }
    }

    /// `self_prev`: L1's self patch before this step. `owner`/`homes` are ground truth, for scoring only.
    pub fn step(&mut self, vis: &Vis, trace: &[f32], self_prev: usize, next: &[f32], owner: &[i8], homes: &[(i8, usize)]) {
        let mut next_id = self.tracks.len();
        let old = &self.tracks;
        let (mut new, moved) = segment(&self.labels, vis, &mut next_id, |k| old[k].missed <= CARRY_N);
        self.tracks.resize(next_id, Track { owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        self.support(&mut new, &moved, vis, next);
        let aim = self.aim;
        let near = |q: usize| match aim {
            Some(t) => t == Some(q),
            None => (q % NP).abs_diff(self_prev % NP) <= 1 && (q / NP).abs_diff(self_prev / NP) <= 1,
        };
        let mut contact = vec![false; next_id];
        let mut alive = vec![Vec::new(); next_id];
        for p in 0..NP * NP {
            if let Some(k) = self.labels[p] {
                contact[k] |= near(p); // last frame's footprint
            }
            if let Some(k) = new[p] {
                alive[k].push(p);
                if let Some(d) = vis.d[p].filter(|_| moving(vis.d[p])) {
                    contact[k] |= source(p, d).any(|(q, _)| near(q)); // where it came from (covers births)
                }
            }
        }
        for (k, ps) in alive.iter().enumerate().filter(|(_, ps)| !ps.is_empty()) {
            let t = &mut self.tracks[k];
            let m = moved.binary_search(&k).is_ok();
            t.frames += 1;
            t.moved += m as usize;
            if contact[k] {
                t.contact += 1;
                t.contact_moved += m as usize;
            } else {
                t.free += 1;
                t.free_moved += m as usize;
            }
            t.trace += ps.iter().map(|&p| trace[p] as f64).sum::<f64>() / ps.len() as f64;
            for c in 0..3 {
                let s: f64 = ps.iter().flat_map(|&p| (0..P * P).map(move |i| ((p / NP * P + i / P) * PX + p % NP * P + i % P) * 3)).map(|i| next[i + c] as f64).sum();
                t.color[c] += s / (ps.len() * P * P) as f64;
            }
            for &p in ps {
                t.owner[(owner[p] + 1) as usize] += 1;
            }
        }
        self.cover.extend(homes.iter().map(|&(id, h)| (id, new[h])));
        self.labels = new;
    }

    /// L2b: a track is supported this frame if it moved or its template still matches. Unsupported tracks
    /// are carried by their last velocity (up to CARRY_N frames) and killed after KILL_M frames.
    fn support(&mut self, new: &mut [Option<usize>], moved: &[usize], vis: &Vis, next: &[f32]) {
        let norm = l1::normalized(next);
        let mut foot = vec![Vec::new(); self.tracks.len()];
        for p in 0..NP * NP {
            if let Some(k) = new[p] {
                foot[k].push(p);
            }
        }
        for (k, t) in self.tracks.iter_mut().enumerate().filter(|(_, t)| !t.dead) {
            if moved.binary_search(&k).is_ok() {
                let ds: Vec<(isize, isize)> = foot[k].iter().filter_map(|&p| vis.d[p].filter(|_| moving(vis.d[p]))).collect();
                let n = ds.len().max(1) as isize;
                (t.v, t.missed, t.off) = ((ds.iter().map(|d| d.0).sum::<isize>() / n, ds.iter().map(|d| d.1).sum::<isize>() / n), 0, (0, 0));
            } else if !foot[k].is_empty() && appears(&t.tmpl, &norm) {
                (t.v, t.missed, t.off) = ((0, 0), 0, (0, 0));
            } else {
                t.missed += 1;
                if t.missed <= CARRY_N && t.v != (0, 0) && !foot[k].is_empty() {
                    t.off = (t.off.0 + t.v.0, t.off.1 + t.v.1);
                    let s = ((t.off.0 + P as isize / 2).div_euclid(P as isize), (t.off.1 + P as isize / 2).div_euclid(P as isize));
                    t.off = (t.off.0 - s.0 * P as isize, t.off.1 - s.1 * P as isize);
                    let from = std::mem::take(&mut foot[k]);
                    from.iter().for_each(|&p| new[p] = None);
                    for p in from {
                        let (x, y) = ((p % NP) as isize + s.0, (p / NP) as isize + s.1);
                        let q = y as usize * NP + x as usize;
                        if x >= 0 && y >= 0 && x < NP as isize && y < NP as isize && new[q].is_none() {
                            new[q] = Some(k);
                            foot[k].push(q);
                        }
                    }
                }
                if t.missed >= KILL_M || foot[k].is_empty() {
                    foot[k].iter().for_each(|&p| new[p] = None);
                    t.dead = true;
                }
                continue;
            }
            t.tmpl = foot[k].iter().map(|&p| (p, patch_px(&norm, p))).collect();
        }
    }
}

fn zscore(x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let (n, d) = (x.len() as f32, x[0].len());
    let mean: Vec<f32> = (0..d).map(|j| x.iter().map(|v| v[j]).sum::<f32>() / n).collect();
    let sd: Vec<f32> = (0..d).map(|j| (x.iter().map(|v| (v[j] - mean[j]).powi(2)).sum::<f32>() / n).sqrt()).map(|s| if s > 1e-9 { s } else { 1.0 }).collect();
    x.iter().map(|v| (0..d).map(|j| (v[j] - mean[j]) / sd[j]).collect()).collect()
}

fn d2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Best of RESTARTS k-means++ runs: (labels, RSS).
pub fn kmeans(x: &[Vec<f32>], k: usize, r: &mut Rng) -> (Vec<usize>, f64) {
    let mut best = (vec![0; x.len()], f64::MAX);
    for _ in 0..RESTARTS {
        let mut c = vec![x[r.below(x.len())].clone()];
        while c.len() < k {
            let w: Vec<f32> = x.iter().map(|v| c.iter().map(|m| d2(v, m)).fold(f32::MAX, f32::min)).collect();
            let mut u = r.uniform() * w.iter().sum::<f32>();
            let i = w.iter().position(|&wi| { u -= wi; u <= 0.0 }).unwrap_or(x.len() - 1);
            c.push(x[i].clone());
        }
        let mut lab = vec![0; x.len()];
        for _ in 0..ITERS {
            let l2: Vec<usize> = x.iter().map(|v| (0..k).min_by(|&a, &b| d2(v, &c[a]).total_cmp(&d2(v, &c[b]))).unwrap()).collect();
            let done = l2 == lab;
            lab = l2;
            for (j, m) in c.iter_mut().enumerate() {
                let mem: Vec<&Vec<f32>> = x.iter().zip(&lab).filter(|&(_, &l)| l == j).map(|(v, _)| v).collect();
                if !mem.is_empty() {
                    *m = (0..m.len()).map(|i| mem.iter().map(|v| v[i]).sum::<f32>() / mem.len() as f32).collect();
                }
            }
            if done {
                break;
            }
        }
        let rss: f64 = x.iter().zip(&lab).map(|(v, &l)| d2(v, &c[l]) as f64).sum();
        if rss < best.1 {
            best = (lab, rss);
        }
    }
    best
}

/// Mean silhouette (Rousseeuw); a point alone in its cluster scores 0.
fn silhouette(x: &[Vec<f32>], lab: &[usize], k: usize) -> f32 {
    let s: f32 = (0..x.len())
        .map(|i| {
            let mut sum = vec![(0f32, 0usize); k];
            for j in (0..x.len()).filter(|&j| j != i) {
                sum[lab[j]].0 += d2(&x[i], &x[j]).sqrt();
                sum[lab[j]].1 += 1;
            }
            let (a, b) = (sum[lab[i]], (0..k).filter(|&c| c != lab[i] && sum[c].1 > 0).map(|c| sum[c].0 / sum[c].1 as f32).fold(f32::MAX, f32::min));
            if a.1 == 0 || b == f32::MAX { 0.0 } else { let a = a.0 / a.1 as f32; (b - a) / a.max(b).max(1e-12) }
        })
        .sum();
    s / x.len() as f32
}

/// k-means on z-scored `x` with k in 2..=KMAX chosen by maximum mean silhouette. Returns (labels, k).
pub fn kinds(x: &[Vec<f32>], r: &mut Rng) -> (Vec<usize>, usize) {
    let z = zscore(x);
    (2..=KMAX.min(z.len() - 1)).map(|k| (kmeans(&z, k, r).0, k)).map(|(l, k)| (silhouette(&z, &l, k), l, k)).max_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, l, k)| (l, k)).unwrap()
}

fn c2(n: usize) -> f64 {
    (n * n.saturating_sub(1)) as f64 / 2.0
}

/// Adjusted Rand index (Hubert and Arabie). Two trivial identical partitions give 1.
pub fn ari(a: &[usize], b: &[usize]) -> f64 {
    let (na, nb) = (a.iter().max().map_or(0, |m| m + 1), b.iter().max().map_or(0, |m| m + 1));
    let mut t = vec![vec![0usize; nb]; na];
    a.iter().zip(b).for_each(|(&i, &j)| t[i][j] += 1);
    let index: f64 = t.iter().flatten().map(|&n| c2(n)).sum();
    let sa: f64 = t.iter().map(|r| c2(r.iter().sum())).sum();
    let sb: f64 = (0..nb).map(|j| c2(t.iter().map(|r| r[j]).sum())).sum();
    let exp = sa * sb / c2(a.len());
    let max = (sa + sb) / 2.0;
    if max == exp { 1.0 } else { (index - exp) / (max - exp) }
}

pub struct SeedResult {
    pub tracks: usize,
    pub fragments: usize,
    pub k: usize,
    pub k_color: usize,
    pub ari: f64,
    pub ari_color: f64,
    pub ari_random: f64,
    pub self_precision: f32, // fraction of the self-cluster that is the body
    pub self_recall: f32,    // fraction of body tracks in the self-cluster
    pub purity: [f32; 5],    // membership-weighted, by the track's majority kind
    pub coverage: [f32; 4],  // fraction of frames an object's home patch is held by a track whose majority it is
    pub table: Vec<String>,
    // L3 block metrics (fixed before any L3 run). A "still cluster" is one where tracks of majority kind
    // background or static item are > 50% of members.
    pub blocks: usize,     // clustered block tracks
    pub block_share: f32,  // share of block tracks in the cluster holding most of them
    pub block_purity: f32, // block fraction of that cluster
    pub block_apart: f32,  // share of block tracks outside still clusters
    pub pushable: bool,    // >= MIN_BLOCKS block tracks, >= 70% of them in one cluster with <= 30% non-block members
    pub pushable_new: bool, // L4's NEW rule (`rule_new`)
}

const MIN_BLOCKS: usize = 3;

/// OLD discovery rule (L3, pre-registered): >= MIN_BLOCKS block tracks (truth 1), >= 70% of them in the one
/// cluster holding most of them (ties: lower id), and that cluster holds <= 30% non-block tracks.
pub fn rule_old(lab: &[usize], truth: &[usize], k: usize) -> bool {
    let count = |j: usize, b: bool| (0..lab.len()).filter(|&i| lab[i] == j && (!b || truth[i] == 1)).count();
    let blocks = truth.iter().filter(|&&t| t == 1).count();
    let bj = (0..k).max_by_key(|&j| (count(j, true), std::cmp::Reverse(j))).unwrap();
    let (nb, nj) = (count(bj, true), count(bj, false));
    blocks >= MIN_BLOCKS && 10 * nb >= 7 * blocks && 10 * (nj - nb) <= 3 * nj
}

/// NEW discovery rule (L4, fixed before its verdict seeds): >= MIN_BLOCKS block tracks, and >= 70% of them lie
/// in clusters whose block purity is >= 70%. A kind may span several clusters.
pub fn rule_new(lab: &[usize], truth: &[usize], k: usize) -> bool {
    let count = |j: usize, b: bool| (0..lab.len()).filter(|&i| lab[i] == j && (!b || truth[i] == 1)).count();
    let blocks = truth.iter().filter(|&&t| t == 1).count();
    let pure: usize = (0..k).map(|j| (count(j, true), count(j, false))).filter(|&(nb, nj)| nj > 0 && 10 * nb >= 7 * nj).map(|(nb, _)| nb).sum();
    blocks >= MIN_BLOCKS && 10 * pure >= 7 * blocks
}

pub fn kind(id: i8) -> usize {
    Truth::kind(&crate::pixel::World::new(0).truth(), id)
}

/// Every object's (true id, home patch). Scoring only.
pub fn homes(t: &Truth) -> Vec<(i8, usize)> {
    std::iter::once(t.body).chain(t.blocks.iter().copied()).chain(t.distractors.iter().copied()).chain(t.items.iter().copied()).enumerate().map(|(i, p)| (i as i8, Truth::home(p).1 * NP + Truth::home(p).0)).collect()
}

/// Adds one episode's coverage and purity counts (scoring only).
pub fn tally(tr: &Tracker, cov: &mut [(usize, usize); 4], pur: &mut [(usize, usize); 5]) {
    for &(id, k) in &tr.cover {
        let c = &mut cov[kind(id)];
        c.1 += 1;
        c.0 += k.is_some_and(|k| tr.tracks[k].majority().0 == id) as usize;
    }
    for t in &tr.tracks {
        let (id, _) = t.majority();
        let p = &mut pur[kind(id)];
        p.0 += t.owner[(id + 1) as usize];
        p.1 += t.owner.iter().sum::<usize>();
    }
}

fn run(seed: u64, m: Mode) -> SeedResult {
    let (mut cont, mut r) = l1::train(seed, m);
    let mut all: Vec<Track> = Vec::new();
    let (mut cov, mut pur) = ([(0usize, 0usize); 4], [(0usize, 0usize); 5]);
    for s in l1::test_seeds(seed) {
        let mut tr = Tracker::new();
        l1::episode_in(s, m, &mut cont, &mut r, |st, _| {
            let self_prev = (0..NP * NP).fold(0, |b, p| if st.trace_before[p] > st.trace_before[b] { p } else { b });
            tr.step(st.vis, st.trace, self_prev, st.next, &patch_owners(&st.after), &homes(&st.after));
        });
        tally(&tr, &mut cov, &mut pur);
        all.extend(tr.tracks);
    }
    cluster(seed, &all, cov, pur)
}

/// Clusters the tracks of one seed by behavior and scores the result against ground truth.
pub fn cluster(seed: u64, all: &[Track], cov: [(usize, usize); 4], pur: [(usize, usize); 5]) -> SeedResult {
    cluster_by(seed, all, cov, pur, Track::feats)
}

/// `cluster` with a custom behavior feature vector per track (L4 swaps feature 3).
pub fn cluster_by(seed: u64, all: &[Track], cov: [(usize, usize); 4], pur: [(usize, usize); 5], feat: impl Fn(&Track) -> Vec<f32>) -> SeedResult {
    let fragments = all.iter().filter(|t| t.frames < MIN_LIFE).count();
    let objs: Vec<&Track> = all.iter().filter(|t| t.frames >= MIN_LIFE).collect();
    let truth: Vec<usize> = objs.iter().map(|t| kind(t.majority().0)).collect();
    let mut kr = Rng::new(seed ^ 0xC1A5_7E25);
    let feats: Vec<Vec<f32>> = objs.iter().map(|t| feat(t)).collect();
    let (lab, k) = kinds(&feats, &mut kr);
    let (lab_c, k_color) = kinds(&objs.iter().map(|t| t.color()).collect::<Vec<_>>(), &mut kr);
    let lab_r: Vec<usize> = objs.iter().map(|_| kr.below(k)).collect();
    // Self-cluster: the one with the highest mean controllability trace (feature 0). No labels used.
    let mean = |j: usize, f: usize| {
        let v: Vec<f32> = (0..objs.len()).filter(|&i| lab[i] == j).map(|i| feats[i][f]).collect();
        (v.iter().sum::<f32>() / v.len().max(1) as f32, v.len())
    };
    let me = (0..k).max_by(|&a, &b| mean(a, 0).0.total_cmp(&mean(b, 0).0)).unwrap();
    let count = |j: usize, kd: &dyn Fn(usize) -> bool| (0..objs.len()).filter(|&i| lab[i] == j && kd(truth[i])).count();
    let in_me = |kd: usize| count(me, &|t| t == kd);
    let n_body = truth.iter().filter(|&&t| t == 0).count();
    let table = (0..k)
        .map(|j| {
            let comp: Vec<String> = (0..5).map(|kd| count(j, &|t| t == kd)).zip(KINDS).filter(|(n, _)| *n > 0).map(|(n, s)| format!("{n} {s}")).collect();
            format!("| {seed} | {j}{} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {} |", if j == me { " (self)" } else { "" }, mean(j, 0).1, mean(j, 0).0, mean(j, 1).0, mean(j, 2).0, mean(j, 3).0, comp.join(", "))
        })
        .collect();
    let blocks = truth.iter().filter(|&&t| t == 1).count();
    let bj = (0..k).max_by_key(|&j| (count(j, &|t| t == 1), std::cmp::Reverse(j))).unwrap();
    let (nb, nj) = (count(bj, &|t| t == 1), mean(bj, 0).1);
    let still = |j: usize| 2 * count(j, &|t| t >= 3) > mean(j, 0).1;
    let frac = |(a, b): (usize, usize)| if b == 0 { f32::NAN } else { a as f32 / b as f32 };
    SeedResult {
        tracks: all.len(),
        fragments,
        k,
        k_color,
        ari: ari(&lab, &truth),
        ari_color: ari(&lab_c, &truth),
        ari_random: ari(&lab_r, &truth),
        self_precision: in_me(0) as f32 / mean(me, 0).1 as f32,
        self_recall: in_me(0) as f32 / n_body.max(1) as f32,
        purity: pur.map(frac),
        coverage: [0, 1, 2, 3].map(|i| frac(cov[i])),
        table,
        blocks,
        block_share: frac((nb, blocks)),
        block_purity: frac((nb, nj)),
        block_apart: frac(((0..k).filter(|&j| !still(j)).map(|j| count(j, &|t| t == 1)).sum(), blocks)),
        pushable: rule_old(&lab, &truth, k),
        pushable_new: rule_new(&lab, &truth, k),
    }
}

pub fn main(seeds: &[u64], m: Mode) {
    let start = std::time::Instant::now();
    let rs: Vec<SeedResult> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds.iter().map(|&s| sc.spawn(move || run(s, m))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let col = |f: &dyn Fn(&SeedResult) -> f32| stats(&rs.iter().map(f).collect::<Vec<_>>());
    println!("L2 objects and kinds, vision {m:?}, seeds {seeds:?}: L1 training, then L1's held-out test episodes with tracking. mean [min,max] over seeds.");
    println!("Tracks per seed: {:?}; fragments (< {MIN_LIFE} frames, not clustered): {:?}; patch {P} px, object {CELL} px.", rs.iter().map(|r| r.tracks).collect::<Vec<_>>(), rs.iter().map(|r| r.fragments).collect::<Vec<_>>());
    println!("\n| true type | segmentation purity (tracks whose majority is this type) | coverage (frames its home patch is held by its own track) |\n|---|---|---|");
    for (i, name) in KINDS.iter().enumerate() {
        println!("| {name} | {} | {} |", col(&|r| r.purity[i]), if i < 4 { col(&|r| r.coverage[i]) } else { "-".into() });
    }
    println!("\n| kinds from | k chosen (silhouette) | ARI vs true kind |\n|---|---|---|");
    println!("| behavior (trace, moving, P(move|no contact), P(move|contact)) | {:?} | {} |", rs.iter().map(|r| r.k).collect::<Vec<_>>(), col(&|r| r.ari as f32));
    println!("| baseline: appearance (mean color) | {:?} | {} |", rs.iter().map(|r| r.k_color).collect::<Vec<_>>(), col(&|r| r.ari_color as f32));
    println!("| baseline: random labels, same k | {:?} | {} |", rs.iter().map(|r| r.k).collect::<Vec<_>>(), col(&|r| r.ari_random as f32));
    println!("\nSelf-cluster (highest mean trace): fraction that is the body {}; fraction of body tracks in it {}.", col(&|r| r.self_precision), col(&|r| r.self_recall));
    println!("Block tracks clustered {:?}; share in their main cluster {} (block purity {}); outside still clusters {}; pushable kind discovered {}/{}.", rs.iter().map(|r| r.blocks).collect::<Vec<_>>(), col(&|r| r.block_share), col(&|r| r.block_purity), col(&|r| r.block_apart), rs.iter().filter(|r| r.pushable).count(), rs.len());
    println!("\n| seed | cluster | n | trace | moving | P(move|no contact) | P(move|contact) | true composition |\n|---|---|---|---|---|---|---|---|");
    rs.iter().flat_map(|r| &r.table).for_each(|l| println!("{l}"));
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::FRAME;

    fn vis(moves: &[(usize, (isize, isize))]) -> Vis {
        let mut d = vec![Some((0, 0)); NP * NP];
        for &(p, v) in moves {
            d[p] = Some(v);
        }
        let m = Mode::Sub { vote: true, coarse: false };
        Vis { sym: d.iter().map(|&v| m.quant(v)).collect(), d }
    }

    #[test]
    fn grouping_merges_patches_that_move_together_and_splits_ones_that_dont() {
        let p = 5 * NP + 5;
        let mut id = 0;
        let (l, moved) = segment(&vec![None; NP * NP], &vis(&[(p, (4, 0)), (p + 1, (4, 0)), (p + NP, (0, 4))]), &mut id, |_| true);
        assert_eq!((l[p], l[p + 1], moved.len()), (Some(0), Some(0), 2));
        assert!(l[p + NP].is_some() && l[p + NP] != l[p], "same neighbors, different motion: two objects");
        // Next frame: object 0 moves one patch right, object 1 stays. Labels follow the motion.
        let (l2, moved) = segment(&l, &vis(&[(p + 1, (4, 0)), (p + 2, (4, 0))]), &mut id, |_| true);
        assert_eq!((l2[p], l2[p + 1], l2[p + 2]), (None, Some(0), Some(0)), "left-behind patch dropped");
        assert_eq!((l2[p + NP], moved), (l[p + NP], vec![0]), "a still object keeps its label");
        assert_eq!(id, 2);
    }

    #[test]
    fn features_on_a_scripted_episode() {
        // X runs right along row 8, far from the self patch. Y sits right of the self patch and moves on
        // steps 0 and 2 (with the self patch following it), stays still on steps 1 and 3.
        let mut tr = Tracker::new();
        let (trace, next, owner) = (vec![0.5f32; NP * NP], vec![0f32; FRAME], vec![-1i8; NP * NP]);
        let (mut x, mut y) = (8 * NP + 1, 2 * NP + 3);
        for t in 0..4 {
            let mut mv = vec![(x + 1, (4, 0))];
            let self_prev = y - 1;
            if t % 2 == 0 {
                mv.push((y + 1, (4, 0)));
                y += 1;
            }
            x += 1;
            tr.step(&vis(&mv), &trace, self_prev, &next, &owner, &[]);
        }
        assert_eq!(tr.tracks.len(), 2);
        let (fy, fx) = (tr.tracks[0].feats(), tr.tracks[1].feats()); // Y is born first: lower patch index
        assert_eq!(fx, vec![0.5, 1.0, 5.0 / 6.0, 0.5], "X: always moves, never touched");
        assert_eq!(fy, vec![0.5, 0.5, 0.5, 3.0 / 6.0], "Y: in contact 4 times, moved twice");
        assert_eq!(tr.tracks[0].contact, 4);
    }

    fn noise(r: &mut Rng) -> Vec<f32> {
        (0..FRAME).map(|_| r.uniform()).collect()
    }

    #[test]
    fn unsupported_track_is_carried_by_its_velocity_and_picked_up_again() {
        // Born moving right at p; then 2 frames where its patch is UNMATCHED and the pixels change (no
        // support): the label is carried one patch right per frame. Motion resumes from there: same track.
        let (mut tr, mut r) = (Tracker::new(), Rng::new(7));
        let (trace, owner, p) = (vec![0f32; NP * NP], vec![-1i8; NP * NP], 5 * NP + 3);
        tr.step(&vis(&[(p, (4, 0))]), &trace, 0, &noise(&mut r), &owner, &[]);
        for i in 1..=2 {
            let mut v = vis(&[]);
            v.d[p + i - 1] = None;
            v.sym[p + i - 1] = 25;
            tr.step(&v, &trace, 0, &noise(&mut r), &owner, &[]);
            assert_eq!((tr.labels[p + i], tr.labels[p + i - 1], tr.tracks[0].missed), (Some(0), None, i), "carried on frame {i}");
        }
        tr.step(&vis(&[(p + 3, (4, 0))]), &trace, 0, &noise(&mut r), &owner, &[]);
        assert_eq!((tr.tracks.len(), tr.labels[p + 3], tr.tracks[0].missed), (1, Some(0), 0));
    }

    #[test]
    fn ghost_cannot_take_over_motion_and_is_killed_after_m_frames() {
        let (mut tr, mut r) = (Tracker::new(), Rng::new(8));
        let (trace, owner, p) = (vec![0f32; NP * NP], vec![-1i8; NP * NP], 5 * NP + 3);
        tr.step(&vis(&[(p, (4, 0))]), &trace, 0, &noise(&mut r), &owner, &[]);
        // The object vanished undetected: everything looks still, its pixels changed. Carried CARRY_N frames, then parked.
        for _ in 0..CARRY_N + 1 {
            tr.step(&vis(&[]), &trace, 0, &noise(&mut r), &owner, &[]);
        }
        let g = p + CARRY_N;
        assert_eq!((tr.labels[g], tr.tracks[0].missed), (Some(0), CARRY_N + 1));
        // A passing object moves down out of the ghost's patch: it must not inherit the ghost's label.
        tr.step(&vis(&[(g + NP, (0, 4))]), &trace, 0, &noise(&mut r), &owner, &[]);
        assert_eq!(tr.labels[g + NP], Some(1), "no takeover: a new track is born");
        while tr.tracks[0].missed < KILL_M - 1 {
            tr.step(&vis(&[]), &trace, 0, &noise(&mut r), &owner, &[]);
            assert!(!tr.tracks[0].dead);
        }
        tr.step(&vis(&[]), &trace, 0, &noise(&mut r), &owner, &[]);
        assert!(tr.tracks[0].dead && !tr.labels.contains(&Some(0)), "killed after KILL_M unsupported frames");
    }

    #[test]
    fn ari_is_one_on_identical_labelings_and_about_zero_on_random_ones() {
        let a = vec![0, 0, 1, 1, 2, 2, 2];
        assert_eq!(ari(&a, &a), 1.0);
        assert!((ari(&a, &[5, 5, 3, 3, 0, 0, 0]) - 1.0).abs() < 1e-12, "label names do not matter");
        let mut r = Rng::new(3);
        let (x, y): (Vec<usize>, Vec<usize>) = (0..5000).map(|_| (r.below(3), r.below(4))).unzip();
        assert!(ari(&x, &y).abs() < 0.01, "{}", ari(&x, &y));
    }

    #[test]
    fn silhouette_kmeans_finds_three_separated_blobs() {
        let mut r = Rng::new(1);
        let x: Vec<Vec<f32>> = (0..90).map(|i| vec![(i % 3) as f32 * 5.0 + r.uniform(), (i % 3 == 1) as u8 as f32 * 5.0 + r.uniform()]).collect();
        let (lab, k) = kinds(&x, &mut r);
        assert_eq!(k, 3);
        assert_eq!(ari(&lab, &(0..90).map(|i| i % 3).collect::<Vec<_>>()), 1.0);
    }
}
