//! L4: a contextual outcome model. "It moves when I push it, unless something is behind it."
//!
//! Context of a directed contact (learner state only, read before the step):
//! - the push direction (my action),
//! - whether the patch beyond the object in that direction is free or occupied by the learner's own occupancy
//!   estimate on the previous frame: salient patches or tracked patches outside its own body, plus the outer
//!   ring of the view (a fixed geometric prior: the edge of the room never changes), plus off-grid.
//!   "Beyond" = the first patch past the object's own footprint (its last-frame track label, or its blob, plus
//!   the patch walked into), stepping along the push direction.
//! The optional "moved on its own recently" context is not used.
//!
//! Models, Laplace-smoothed counts:
//! - per track: `Track::dctx` = [(contacts, moves) beyond free, (contacts, moves) beyond occupied];
//! - per kind, two copies: the policy's (indexed like L3c's kind memory, used for curiosity), and a measurement
//!   kind memory (L3b `Kinds`, kept per arm, identical procedure in every arm) used to score code length.
//!   Measurement buckets: 0 = untracked still blob, 1 = track younger than MIN_OBS, 2 + j = kind j.
//! Code length: outcomes of contacts in odd episodes (held out) coded with counts from even episodes only,
//! contextual key (bucket, beyond occupied) vs context-free key (bucket). Saved bits > 0 = real knowledge.
//!
//! Kind features for clustering: L2's [trace, moving, P(move | no contact), P(move | directed, beyond free)].
//! Policy: L3c unchanged, except a candidate's (n, k) are its kind's counts IN THE CONTEXT it would be pushed in
//! now (greedy approach direction from me, beyond patch occupancy), so pushes into occupied space stop being
//! interesting once that context is learned.
//!
//! Pre-registered (written here before the verdict seeds 16-21 were run):
//! - OLD rule = L3's (`l2::rule_old`): >= 70% of block tracks in one cluster holding <= 30% non-block tracks.
//! - NEW rule (`l2::rule_new`): >= 70% of block tracks lie in clusters whose block purity is >= 70%.
//! - Both are applied to clusterings on the L4 features. Win: under NEW, L4 finds pushable on at least as many
//!   of the 6 verdict seeds as random, AND L4's contextual model saves bits (summed over the set's seeds) over
//!   the context-free one on held-out contacts, on both verdict sets 16-18 and 19-21.

use crate::l1::{self, Contingency, Mode, NP, Vis};
use crate::l2::{self, Track, Tracker, moving};
use crate::l3::{Thing, act_greedy_q, aim, blobs, salient};
use crate::l3b::Kinds;
use crate::l3c::{self, Cand, M, MIN_OBS, own_patches, per_k};
use crate::pixel::{Truth, World};
use crate::stats;
use keyframe::model::Rng;
use std::collections::HashMap;

const POL: [&str; 3] = ["random", "L3c", "L4"];
const TYPES: [&str; 5] = ["body", "block", "distractor", "static", "background"];

fn ring(p: usize) -> bool {
    let (x, y) = (p % NP, p / NP);
    x == 0 || y == 0 || x == NP - 1 || y == NP - 1
}

/// Learner state before a step, for the context of this step's contact.
pub struct Pre {
    pub occ: Vec<bool>,
    labels: Vec<Option<usize>>,
    blobs: Vec<Vec<usize>>, // untracked salient blobs, own body patches removed
    contacts: Vec<(usize, usize)>,
    prev: Vec<f32>, // L8: the frame before the step
}

impl Pre {
    pub fn new(me: usize, prev: &[f32], tr: &Tracker) -> Pre {
        let own = own_patches(me, tr);
        Pre {
            occ: occupancy(prev, tr, &own),
            labels: tr.labels.clone(),
            blobs: blobs(prev).into_iter().map(|b| b.into_iter().filter(|&p| !own[p]).collect::<Vec<_>>()).filter(|b| !b.is_empty() && b.iter().all(|&p| tr.labels[p].is_none())).collect(),
            contacts: tr.tracks.iter().map(|t| (t.contact, t.contact_moved)).collect(),
            prev: prev.to_vec(),
        }
    }
}

/// The learner's occupancy estimate: the view's outer ring, or salient / tracked patches that are not its own body.
pub fn occupancy(prev: &[f32], tr: &Tracker, own: &[bool]) -> Vec<bool> {
    let sal = salient(prev);
    (0..NP * NP).map(|p| ring(p) || (!own[p] && (sal[p] || tr.labels[p].is_some()))).collect()
}

/// First patch past the object (`inside`) from `q` along action `a`; None = off-grid (occupied).
pub fn beyond(q: usize, a: usize, inside: impl Fn(usize) -> bool) -> Option<usize> {
    let mut b = q;
    loop {
        b = aim(b, a)?;
        if !inside(b) {
            return Some(b);
        }
    }
}

fn occupied(occ: &[bool], b: Option<usize>) -> usize {
    b.map_or(true, |b| occ[b]) as usize
}

/// One directed contact. `truth` (true type of the patch walked into) is for scoring only.
#[derive(Clone, Copy)]
pub struct Ev {
    pub ep: usize,
    pub bucket: usize,
    pub occ: usize,
    pub moved: bool,
    pub truth: usize,
}

#[derive(Clone, Default)]
pub struct Ctx {
    pub contextual: bool, // L4 policy: targets scored by the contextual kind model
    pub ep: usize,
    pub mk: Kinds,                     // measurement kind memory
    pub pk: Vec<[(usize, usize); 2]>,  // policy kinds' contextual counts (index = L3c kind id)
    pub pstill: [(usize, usize); 2],   // policy "still thing" kind, by context
    pub evs: Vec<Ev>,
    pub roll: [[(usize, usize); 2]; 2], // L8 (src/l8.rs): (passes, went on) one more patch past the first; [untracked still thing / track][next patch free / occupied]
    pub slides: Vec<Slide>,        // L8: one per step with a directed contact
}

/// L8: one directed contact, seen along the push line. Learner state, except `truth`.
#[derive(Clone, Debug)]
pub struct Slide {
    pub ep: usize,
    pub bucket: usize,
    pub line: Vec<bool>, // occupancy estimate (before the step) of the patches past the object along the push, until off-grid
    pub moved: bool,     // L4's outcome for this contact
    pub seen: usize,     // where it went: if something (me) moved into the object's patch, the first patch j >= 1 along the
                         // line that now looks like the object did (and did not before); else 0
    pub truth: Option<usize>, // scoring only: the true block's displacement in cells, if the thing walked into is a block
}

impl Slide {
    /// Occupancy of the j-th patch past the object (1-based); off-grid = occupied.
    pub fn occ(&self, j: usize) -> usize {
        self.line.get(j - 1).is_none_or(|&o| o) as usize
    }
}

impl Ctx {
    /// L4 curiosity: each candidate carries its kind's counts in the context it would be pushed in now.
    pub fn rescore(&self, me: usize, cs: &mut [Cand], of: &[(usize, usize)], p: &Pre) {
        for c in cs.iter_mut() {
            let (a, q) = act_greedy_q(me, &Thing { foot: c.foot.clone(), n: 0, k: 0 });
            let o = occupied(&p.occ, beyond(q, a, |x| c.foot.contains(&x)));
            let (n, k) = match c.track {
                Some(i) => of.iter().find(|x| x.0 == i).and_then(|&(_, j)| self.pk.get(j)).map_or((0, 0), |v| v[o]),
                None => self.pstill[o],
            };
            (c.n, c.k) = (n, k);
        }
    }

    /// Records this step's directed contact (if any) with its context, after `tr.step`.
    #[allow(clippy::too_many_arguments)]
    pub fn post(&mut self, p: &Pre, me: usize, a: usize, vis: &Vis, tr: &mut Tracker, of: &[(usize, usize)], still: &[Vec<usize>], own0: &[i8], t0: &Truth, t1: &Truth, next: &[f32]) {
        let Some(q) = aim(me, a) else { return };
        let n0 = self.evs.len();
        let truth = if own0[q] < 0 { 4 } else { t0.kind(own0[q]) };
        let mut any = false;
        for i in 0..tr.tracks.len() {
            let (n0, k0) = p.contacts.get(i).copied().unwrap_or((0, 0));
            if tr.tracks[i].contact == n0 {
                continue;
            }
            any = true;
            let moved = tr.tracks[i].contact_moved > k0;
            let o = occupied(&p.occ, beyond(q, a, |x| x == q || p.labels[x] == Some(i)));
            let bucket = if tr.tracks[i].frames >= MIN_OBS { 2 + self.mk.assign(&tr.tracks[i]).unwrap() } else { 1 };
            self.evs.push(Ev { ep: self.ep, bucket, occ: o, moved, truth });
            let d = &mut tr.tracks[i].dctx[o];
            (d.0, d.1) = (d.0 + 1, d.1 + moved as usize);
            if let Some(&(_, j)) = of.iter().find(|x| x.0 == i).filter(|_| self.contextual) {
                if self.pk.len() <= j {
                    self.pk.resize(j + 1, [(0, 0); 2]);
                }
                let d = &mut self.pk[j][o];
                (d.0, d.1) = (d.0 + 1, d.1 + moved as usize);
            }
        }
        let mv = |f: &[usize]| f.iter().any(|&x| moving(vis.d[x]));
        if !any {
            if let Some(b) = p.blobs.iter().find(|b| b.contains(&q)) {
                let o = occupied(&p.occ, beyond(q, a, |x| b.contains(&x)));
                self.evs.push(Ev { ep: self.ep, bucket: 0, occ: o, moved: mv(b), truth });
            }
        }
        if self.contextual {
            for f in still.iter().filter(|f| f.contains(&q)) {
                let o = occupied(&p.occ, beyond(q, a, |x| f.contains(&x)));
                let d = &mut self.pstill[o];
                (d.0, d.1) = (d.0 + 1, d.1 + mv(f) as usize);
            }
        }
        if let Some(e) = self.evs.get(n0..).and_then(|v| v.last()).copied() {
            self.slides.push(slide(e, p, q, a, vis, next, own0, t0, t1));
            let s = self.slides.last().unwrap();
            for j in 1..=s.seen {
                let d = &mut self.roll[(s.bucket > 0) as usize][s.occ(j + 1)];
                (d.0, d.1) = (d.0 + 1, d.1 + (j < s.seen) as usize);
            }
        }
    }

    pub fn end(&mut self, tracks: &[Track]) {
        self.mk.consolidate(&tracks.iter().filter(|t| t.frames >= MIN_OBS).cloned().collect::<Vec<Track>>());
        self.ep += 1;
    }
}

/// L8: the push line past `q` along `a`, and where something arrived on it after the step.
#[allow(clippy::too_many_arguments)]
fn slide(e: Ev, p: &Pre, q: usize, a: usize, vis: &Vis, next: &[f32], own0: &[i8], t0: &Truth, t1: &Truth) -> Slide {
    use crate::l1::{MATCH_MSE, P, normalized};
    let line: Vec<usize> = std::iter::successors(aim(q, a), |&b| aim(b, a)).collect();
    let d = [(0, -1), (0, 1), (-1, 0), (1, 0)][a];
    let through = vis.d[q] == Some((d.0 * P as isize, d.1 * P as isize)); // something (me) moved into the object's patch: the push went through
    let (f0, f1) = (normalized(&p.prev), normalized(next));
    let px = |f: &[f32], b: usize| (0..P * P).flat_map(move |i| { let j = ((b / NP * P + i / P) * crate::pixel::PX + b % NP * P + i % P) * 3; f[j..j + 3].to_vec() }).collect::<Vec<f32>>();
    let obj = px(&f0, q);
    // the thing I pushed is now at b: patch b looks like the object did, and did not before
    let looks = |f: &[f32], b: usize| px(f, b).iter().zip(&obj).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / (P * P * 3) as f32 <= MATCH_MSE;
    let arrived = |b: usize| looks(&f1, b) && !looks(&f0, b);
    let id = own0[q];
    let truth = (id >= 0 && t0.kind(id) == 1).then(|| {
        let (b0, b1) = (Truth::home(t0.blocks[id as usize - 1]), Truth::home(t1.blocks[id as usize - 1]));
        b0.0.abs_diff(b1.0) + b0.1.abs_diff(b1.1)
    });
    Slide { ep: e.ep, bucket: e.bucket, line: line.iter().map(|&b| p.occ[b]).collect(), moved: e.moved, seen: if through { line.iter().position(|&b| arrived(b)).map_or(0, |j| j + 1) } else { 0 }, truth }
}

/// Held-out code length of contact outcomes: (held-out contacts, bits). Counts from even episodes, coding odd
/// ones; Laplace predictive per key (bucket, occ) if `contextual`, else per bucket.
pub fn code_bits(evs: &[Ev], contextual: bool) -> (usize, f64) {
    let key = |e: &Ev| (e.bucket, if contextual { e.occ } else { 0 });
    let mut c: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    for e in evs.iter().filter(|e| e.ep % 2 == 0) {
        let v = c.entry(key(e)).or_default();
        (v.0, v.1) = (v.0 + 1, v.1 + e.moved as usize);
    }
    let test: Vec<&Ev> = evs.iter().filter(|e| e.ep % 2 == 1).collect();
    let bits = test
        .iter()
        .map(|e| {
            let (n, k) = c.get(&key(e)).copied().unwrap_or((0, 0));
            let p = (k + 1) as f64 / (n + 2) as f64;
            -(if e.moved { p } else { 1.0 - p }).log2()
        })
        .sum();
    (test.len(), bits)
}

/// L4 kind features: L2's, with P(move | contact) replaced by P(move | directed contact, beyond free).
pub fn feats4(t: &Track) -> Vec<f32> {
    let mut f = t.feats();
    f[3] = (t.dctx[0].1 as f32 + 1.0) / (t.dctx[0].0 as f32 + 2.0);
    f
}

struct R {
    m: M,
    cl: l2::SeedResult,     // L4 features
    cl_old: l2::SeedResult, // L2 features (reference)
    first: Option<usize>,   // NEW rule, L4 features
    kinds: usize,
    cx: Ctx,
}

fn arm(seed: u64, pol: usize, mut cont: Contingency) -> R {
    let mut r = Rng::new(seed ^ 0x0013_A3F0); // same action RNG and worlds as L3 / L3b / L3c
    let (mut m, mut all, mut km, mut first) = (M::default(), Vec::new(), Kinds::default(), None);
    let mut cx = Ctx { contextual: pol == 2, ..Default::default() };
    let (mut cov, mut pur) = ([(0usize, 0usize); 4], [(0usize, 0usize); 5]);
    for ep in 0..25u64 {
        let tr = l3c::episode(World::new(2_000_000 + seed * 1000 + ep), if pol == 0 { 0 } else { 2 }, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
        l2::tally(&tr, &mut cov, &mut pur);
        all.extend(tr.tracks);
        if first.is_none() && all.iter().filter(|t| t.frames >= 20).count() >= 4 && l2::cluster_by(seed, &all, cov, pur, feats4).pushable_new {
            first = Some((ep as usize + 1) * l1::EP_LEN);
        }
    }
    R { m, cl: l2::cluster_by(seed, &all, cov, pur, feats4), cl_old: l2::cluster(seed, &all, cov, pur), first, kinds: km.protos.len(), cx }
}

fn run(seeds: &[u64]) -> Vec<Vec<R>> {
    std::thread::scope(|sc| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&s| {
                sc.spawn(move || {
                    let (cont, _) = l1::train(s, Mode::Cells);
                    std::thread::scope(|sc2| {
                        let hs: Vec<_> = (0..POL.len()).map(|p| { let c = cont.clone(); sc2.spawn(move || arm(s, p, c)) }).collect();
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    })
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

/// Held-out bits saved by context, summed over the set's seeds: (contacts, context-free bits, contextual bits).
fn saved(rs: &[Vec<R>], p: usize) -> (usize, f64, f64) {
    rs.iter().fold((0, 0.0, 0.0), |acc, r| {
        let ((n, cf), (_, cx)) = (code_bits(&r[p].cx.evs, false), code_bits(&r[p].cx.evs, true));
        (acc.0 + n, acc.1 + cf, acc.2 + cx)
    })
}

fn table(seeds: &[u64], rs: &[Vec<R>]) {
    println!("\nseeds {seeds:?}, mean [min,max] over seeds\n| policy | contacts/1k: block | distractor | static | directed contacts/1k: block | distractor | static | pushes/1k | self-loc | ARI (L4 feats) | pushable OLD | pushable NEW | OLD rule, L2 feats | first NEW discovery (steps) | switches/100 | mean streak | kinds at end | held-out contacts | bits/contact context-free | contextual | bits saved (set total) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (i, name) in POL.iter().enumerate() {
        let col = |f: &dyn Fn(&R) -> f32| stats(&rs.iter().map(|r| f(&r[i])).collect::<Vec<_>>());
        let cnt = |f: &dyn Fn(&R) -> bool| format!("{}/{}", rs.iter().filter(|r| f(&r[i])).count(), rs.len());
        let firsts: Vec<String> = rs.iter().map(|r| r[i].first.map_or("never".into(), |s| s.to_string())).collect();
        let (sw, st) = if i == 0 { ("n/a".into(), "n/a".into()) } else { (col(&|a| 100.0 * a.m.sw as f32 / a.m.sc.steps as f32), col(&|a| a.m.streaks.iter().sum::<usize>() as f32 / a.m.streaks.len().max(1) as f32)) };
        let (n, cf, cx) = saved(rs, i);
        println!(
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {sw} | {st} | {} | {n} | {:.3} | {:.3} | {:.1} |",
            col(&|a| per_k(a.m.sc.contacts[0], &a.m)),
            col(&|a| per_k(a.m.sc.contacts[1], &a.m)),
            col(&|a| per_k(a.m.sc.contacts[2], &a.m)),
            col(&|a| per_k(a.m.dir[0], &a.m)),
            col(&|a| per_k(a.m.dir[1], &a.m)),
            col(&|a| per_k(a.m.dir[2], &a.m)),
            col(&|a| per_k(a.m.sc.pushes, &a.m)),
            col(&|a| a.m.sc.hits as f32 / a.m.sc.frames as f32),
            col(&|a| a.cl.ari as f32),
            cnt(&|a| a.cl.pushable),
            cnt(&|a| a.cl.pushable_new),
            cnt(&|a| a.cl_old.pushable),
            firsts.join(", "),
            if i == 0 { "n/a".into() } else { col(&|a| a.kinds as f32) },
            cf / n.max(1) as f64,
            cx / n.max(1) as f64,
            cf - cx,
        );
    }
    println!("\nP(move | directed contact, beyond free) and (beyond occupied) by true type of the patch walked into, pooled over seeds, all episodes: moves/contacts = rate");
    println!("| policy | {} |\n|---|---|---|---|---|---|", TYPES.join(" | "));
    for (i, name) in POL.iter().enumerate() {
        let cells: Vec<String> = (0..5)
            .map(|ty| {
                let f = |o: usize| {
                    let (n, k) = rs.iter().flat_map(|r| &r[i].cx.evs).filter(|e| e.truth == ty && e.occ == o).fold((0, 0), |a, e| (a.0 + 1, a.1 + e.moved as usize));
                    if n == 0 { "-".to_string() } else { format!("{k}/{n}={:.2}", k as f32 / n as f32) }
                };
                format!("free {}; occ {}", f(0), f(1))
            })
            .collect();
        println!("| {name} | {} |", cells.join(" | "));
    }
    for i in [0, 2] {
        println!("{} clusters (L4 feats) | seed | cluster | n | trace | moving | P(move|no contact) | P(move|directed, free) | true composition |", POL[i]);
        rs.iter().flat_map(|r| &r[i].cl.table).for_each(|l| println!("{l}"));
    }
}

/// `new`: the verdict sets 16-18 and 19-21, run once. Otherwise the dev set 1-3.
pub fn main(new: bool) {
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![16, 17, 18], vec![19, 20, 21]] } else { vec![vec![1, 2, 3]] };
    println!("L4, cells, contextual outcome model; L1 training (random), then 25 fresh worlds x {} steps per policy. Policy = L3c (MIN_OBS {MIN_OBS}); L4 = L3c with targets scored by contextual kind counts. Held-out = odd episodes, counts from even ones.", l1::EP_LEN);
    let all: Vec<Vec<Vec<R>>> = sets.iter().map(|s| run(s)).collect();
    for (s, rs) in sets.iter().zip(&all) {
        table(s, rs);
    }
    if new {
        // Pre-registered (see module doc): NEW-rule pushable L4 >= random over the 6 seeds AND L4 saves bits on both sets.
        let found = |p: usize| all.iter().flatten().filter(|r| r[p].cl.pushable_new).count();
        let sv: Vec<f64> = all.iter().map(|rs| { let (_, cf, cx) = saved(rs, 2); cf - cx }).collect();
        println!(
            "\nverdict: NEW-rule pushable L4 {}/6 vs random {}/6 (OLD rule: L4 {}/6, random {}/6); L4 bits saved by context per set: {}; L4 WINS: {}",
            found(2),
            found(0),
            all.iter().flatten().filter(|r| r[2].cl.pushable).count(),
            all.iter().flatten().filter(|r| r[0].cl.pushable).count(),
            sv.iter().map(|s| format!("{s:.1}")).collect::<Vec<_>>().join(", "),
            found(2) >= found(0) && sv.iter().all(|&s| s > 0.0)
        );
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{FRAME, N_OBJECTS};

    #[test]
    fn context_uses_learner_state_only() {
        let me = 5 * NP + 5;
        let mut tr = Tracker::new();
        tr.labels[me] = Some(0);
        tr.labels[me + 2] = Some(1);
        tr.tracks.push(Track { frames: 50, owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        tr.tracks.push(Track { frames: 50, contact: 1, owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        let frame = vec![0.5f32; FRAME]; // flat floor: nothing salient
        let ctx = |tr: &Tracker| {
            let p = Pre::new(me, &frame, tr);
            let o = |q: usize, a: usize| occupied(&p.occ, beyond(q, a, |x| x == q));
            (p.occ.clone(), o(me + 1, 3), o(me + 1, 0), o(NP + 1, 0))
        };
        let before = ctx(&tr);
        assert_eq!((before.1, before.2, before.3), (1, 0, 1), "tracked patch beyond: occupied; floor: free; wall ring: occupied");
        assert!(!before.0[me], "own body is not an obstacle");
        tr.tracks[1].owner[2] = 9; // ground-truth fields of the tracker
        tr.cover.push((3, Some(1)));
        assert_eq!(ctx(&tr), before);
        assert_eq!(beyond(me + 2, 3, |x| x == me + 2 || x == me + 3), Some(me + 4), "beyond skips the object's own footprint");
        assert_eq!(beyond(NP - 1, 3, |_| false), None, "off-grid");
    }

    #[test]
    fn contextual_model_learns_moves_unless_blocked_and_saves_bits() {
        let mut r = Rng::new(5);
        let evs: Vec<Ev> = (0..400)
            .map(|i| {
                let occ = (r.uniform() < 0.3) as usize;
                Ev { ep: i % 4, bucket: 2, occ, moved: occ == 0 && r.uniform() < 0.95, truth: 1 }
            })
            .collect();
        let ((n, cf), (n2, cx)) = (code_bits(&evs, false), code_bits(&evs, true));
        assert_eq!((n, n2), (200, 200));
        assert!(cf - cx > 50.0, "context saves bits: {cf:.1} vs {cx:.1}");
        // and a context that carries no information saves nothing (costs a little)
        let shuffled: Vec<Ev> = evs.iter().map(|e| Ev { occ: (r.uniform() < 0.3) as usize, ..*e }).collect();
        let (cf2, cx2) = (code_bits(&shuffled, false).1, code_bits(&shuffled, true).1);
        assert!(cx2 > cf2 - 5.0, "{cf2:.1} vs {cx2:.1}");
        // per-track feature: P(move | free) near 1 while the context-free rate is diluted by blocked pushes
        let [f, o] = evs.iter().fold([(0, 0); 2], |mut c, e| { c[e.occ].0 += 1; c[e.occ].1 += e.moved as usize; c });
        let t = Track { frames: 50, contact: f.0 + o.0, contact_moved: f.1 + o.1, dctx: [f, o], owner: vec![0; N_OBJECTS + 1], ..Default::default() };
        assert!(feats4(&t)[3] > 0.9 && t.feats()[3] < 0.8, "{:?} {:?}", feats4(&t), t.feats());
    }

    #[test]
    fn discovery_rules_on_hand_made_clusters() {
        use crate::l2::{rule_new, rule_old};
        // truth: 1 = block, 2 = distractor, 4 = background
        let truth = [1, 1, 1, 1, 1, 1, 2, 2, 4, 4];
        // all blocks in one pure cluster: both rules
        let one = [0, 0, 0, 0, 0, 0, 1, 1, 2, 2];
        assert!(rule_old(&one, &truth, 3) && rule_new(&one, &truth, 3));
        // blocks split over two pure clusters: only NEW
        let split = [0, 0, 0, 1, 1, 1, 2, 2, 2, 2];
        assert!(!rule_old(&split, &truth, 3) && rule_new(&split, &truth, 3));
        // all blocks in one cluster that is 60% blocks: neither
        let mixed = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        assert!(!rule_old(&mixed, &truth, 2) && !rule_new(&mixed, &truth, 2));
        // 4 of 6 blocks (67%) in pure clusters, the rest with ghosts: neither
        let part = [0, 0, 1, 1, 2, 2, 2, 2, 2, 2];
        assert!(!rule_old(&part, &truth, 3) && !rule_new(&part, &truth, 3));
        // too few block tracks: neither
        let few = [1, 1, 4, 4];
        assert!(!rule_old(&[0, 0, 1, 1], &few, 2) && !rule_new(&[0, 0, 1, 1], &few, 2));
    }
}
