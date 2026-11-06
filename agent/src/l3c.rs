//! L3c: kind-level curiosity (L3b's target score) with the root causes found by diag3 fixed.
//!
//! 1. Target persistence through arrival. The blob filter ignores the learner's own body patches ("me" plus
//!    the track holding "me"), so a still item whose blob merged with the body blob stays a candidate. A target
//!    is kept (re-found by track id, or by an overlapping footprint for a still thing) until the agent walks
//!    into it (directed contact) or T_OUT steps pass.
//! 2. Low-evidence tracks are not targets: younger than MIN_OBS frames, unsupported this frame (missed > 0,
//!    i.e. carried or ghost-like), or never in directed contact with me (dev-set finding: 92% of block tracks
//!    are born from or met by my push, 16% of background ghosts are). Untracked still blobs stay targets.
//! 3. Navigation: BFS over the learner's occupancy estimate (salient or tracked patches other than its own body
//!    and the target, plus patches where its own move was blocked during this pursuit). With an unobstructed
//!    view this is the greedy step; when the greedy step is blocked it is a detour. When the self-estimate is
//!    unreliable (trace margin < MARGIN bits), a random move instead of aiming.
//! 4. Kind memory: L3b's `Kinds`, but a track joins or founds a kind only after MIN_OBS frames (was 5).
//!
//! Policy input is learner state only: L1's trace, L2b's tracker labels and counts, saliency, kind memory.
//! Arms: random, L3b (mirrors `l3::episode` exactly, same RNG draws), L3c, L3c without fix 1. Cell world,
//! same worlds, L1 counts and action RNG seed as L3/L3b. Settings below were chosen on dev seeds 1-3 only, then frozen
//! before the verdict seeds 10-15 were run.

use crate::l1::{self, Contingency, Mode, NP, carry, see};
use crate::l2::{self, Track, Tracker, moving, patch_owners};
use crate::l3::{self, EPS, Score, act_greedy_q, aim, argmax, blobs, progress, salient, touching};
use crate::l3b::{self, Kinds};
use crate::pixel::{ACTIONS, CELL, NOOP, Pos, Truth, World, neighbor};
use crate::stats;
use keyframe::model::Rng;

pub const MIN_OBS: usize = 30; // fixes 2 and 4: frames before a track has a kind and can be a target
pub const T_OUT: usize = 25; // fix 1: give up a target after this many steps
const MARGIN: f32 = 0.5; // fix 3: bits by which "me" must beat the best patch outside its 3x3 neighbourhood
const POL: [&str; 4] = ["random", "L3b kind-curious", "L3c", "L3c without fix 1"];

pub struct Cand {
    pub foot: Vec<usize>,
    pub n: usize,
    pub k: usize,
    pub track: Option<usize>, // None = untracked still blob ("still thing" kind)
}

pub struct Target {
    pub foot: Vec<usize>,
    pub track: Option<usize>,
    pub age: usize,
}

fn dist(a: usize, b: usize) -> usize {
    (a % NP).abs_diff(b % NP) + (a / NP).abs_diff(b / NP)
}
fn near(me: usize, foot: &[usize]) -> usize {
    foot.iter().map(|&p| dist(me, p)).min().unwrap_or(usize::MAX)
}

/// The learner's own body patches: "me" and every patch of the track holding "me".
pub fn own_patches(me: usize, tr: &Tracker) -> Vec<bool> {
    (0..NP * NP).map(|p| p == me || (tr.labels[me].is_some() && tr.labels[p] == tr.labels[me])).collect()
}

/// Candidate things with their kind's counts, and (track, kind) for the tracks shown. `fix1`: drop own
/// body patches from blobs before the "untracked" filter.
pub fn candidates(me: usize, tr: &Tracker, bl: &[Vec<usize>], own: &[bool], km: &mut Kinds, fix1: bool) -> (Vec<Cand>, Vec<(usize, usize)>) {
    let mut foot = vec![Vec::new(); tr.tracks.len()];
    (0..NP * NP).for_each(|p| if let Some(k) = tr.labels[p] { foot[k].push(p) });
    let (mut cs, mut of) = (Vec::new(), Vec::new());
    for (i, (t, f)) in tr.tracks.iter().zip(foot).enumerate() {
        if t.dead || t.missed > 0 || t.contact == 0 || t.frames < MIN_OBS || f.is_empty() || f.contains(&me) {
            continue;
        }
        if let Some(j) = km.assign(t) {
            cs.push(Cand { foot: f, n: km.protos[j].n, k: km.protos[j].k, track: Some(i) });
            of.push((i, j));
        }
    }
    for b in bl {
        let f: Vec<usize> = b.iter().copied().filter(|&p| !fix1 || !own[p]).collect();
        if !f.is_empty() && !f.contains(&me) && f.iter().all(|&p| tr.labels[p].is_none()) {
            cs.push(Cand { foot: f, n: km.still.0, k: km.still.1, track: None });
        }
    }
    (cs, of)
}

/// Highest expected progress of the kind's contact outcome, then nearest (L3's `target` rule).
pub fn pick(me: usize, cs: &[Cand]) -> Option<&Cand> {
    cs.iter().max_by(|x, y| progress(x.n, x.k).total_cmp(&progress(y.n, y.k)).then(near(me, &y.foot).cmp(&near(me, &x.foot))))
}

/// Keeps the current target if `persist` and it is still valid, else picks a new one. Returns true if newly picked.
pub fn update_target(cur: &mut Option<Target>, me: usize, cs: &[Cand], tr: &Tracker, persist: bool) -> bool {
    if let Some(t) = cur.as_mut().filter(|_| persist) {
        t.age += 1;
        let keep = t.age <= T_OUT
            && match t.track {
                Some(i) => {
                    let f: Vec<usize> = (0..NP * NP).filter(|&p| tr.labels[p] == Some(i)).collect();
                    if !f.is_empty() {
                        t.foot = f;
                    }
                    !tr.tracks[i].dead
                }
                None => {
                    // a still thing stays put: re-found by overlap, else remembered where it was
                    if let Some(c) = cs.iter().find(|c| c.track.is_none() && c.foot.iter().any(|p| t.foot.contains(p))) {
                        t.foot = c.foot.clone();
                    }
                    true
                }
            };
        if keep && !t.foot.contains(&me) {
            return false;
        }
    }
    *cur = pick(me, cs).map(|c| Target { foot: c.foot.clone(), track: c.track, age: 0 });
    true
}

/// First action of a shortest 4-connected path from `me` into any `goal` patch avoiding `occ`; greedy axis
/// order breaks ties. No path: the greedy step.
pub fn step(me: usize, goal: &[usize], occ: &[bool]) -> usize {
    let q = *goal.iter().min_by_key(|&&p| dist(me, p)).unwrap();
    let (dx, dy) = ((q % NP) as isize - (me % NP) as isize, (q / NP) as isize - (me / NP) as isize);
    let (h, v) = (if dx > 0 { 3 } else { 2 }, if dy > 0 { 1 } else { 0 });
    let opp = |a: usize| [1, 0, 3, 2][a];
    let order = if dx.abs() >= dy.abs() { [h, v, opp(v), opp(h)] } else { [v, h, opp(h), opp(v)] };
    let mut first = vec![None; NP * NP];
    let mut queue = std::collections::VecDeque::from([me]);
    while let Some(p) = queue.pop_front() {
        for &a in &order {
            let Some(n) = aim(p, a) else { continue };
            if n == me || first[n].is_some() || (occ[n] && !goal.contains(&n)) {
                continue;
            }
            first[n] = Some(first[p].unwrap_or(a));
            if goal.contains(&n) {
                return first[n].unwrap();
            }
            queue.push_back(n);
        }
    }
    order[0]
}

/// The L3c action: (action, pursuing). EPS random; random move when the self-estimate margin is low.
pub fn act(me: usize, tgt: Option<&Target>, occ: &[bool], margin: f32, r: &mut Rng) -> (usize, bool) {
    let explore = r.uniform() < EPS;
    match tgt.filter(|_| !explore) {
        None => (r.below(ACTIONS), false),
        Some(_) if margin < MARGIN => (r.below(4), false),
        Some(t) => (step(me, &t.foot, occ), true),
    }
}

/// How far "me" beats the best patch outside its 3x3 neighbourhood, in trace bits.
pub fn margin(trace: &[f32], me: usize) -> f32 {
    let out = (0..NP * NP).filter(|&p| (p % NP).abs_diff(me % NP) > 1 || (p / NP).abs_diff(me / NP) > 1).map(|p| trace[p]).fold(f32::MIN, f32::max);
    trace[me] - out
}

fn cell(p: Pos) -> Pos {
    (p.0 / CELL, p.1 / CELL)
}

#[derive(Default)]
pub(crate) struct M {
    pub sc: Score,
    pub dir: [usize; 3], // ground truth: steps whose action walks into a block / distractor / item
    pub pursue: usize,
    pub sw: usize,
    pub streaks: Vec<usize>,
    pub near: usize,
    pub lowmargin: usize,
    pub tgt: [usize; 5], // ground truth: pursuit steps by true type of the target [body block dist static bg]
}

/// One episode for policy `pol` (index into POL). Learner calls mirror `l3::episode`; ground truth only scores.
/// `cx`: L4 (src/l4.rs) records contextual contact outcomes, and if `cx.contextual` (with pol 2) scores targets by
/// its contextual kind model. None (every pre-L4 mode) leaves the episode unchanged.
pub(crate) fn episode(mut w: World, pol: usize, cont: &mut Contingency, r: &mut Rng, km: &mut Kinds, m: &mut M, cx: Option<&mut crate::l4::Ctx>) -> Tracker {
    episode_in(&mut w, pol, cont, r, km, m, cx).0
}

/// `episode` on a borrowed world. Also returns the learner's end state: (tracker, trace, last frame, actions taken).
/// L5 (src/l5.rs) continues from that state; the actions let it rebuild the world by replay (`Rng` is not `Clone`).
#[allow(clippy::type_complexity)]
pub(crate) fn episode_in<W: crate::l5::Arena>(w: &mut W, pol: usize, cont: &mut Contingency, r: &mut Rng, km: &mut Kinds, m: &mut M, cx: Option<&mut crate::l4::Ctx>) -> (Tracker, Vec<f32>, Vec<f32>, Vec<usize>) {
    episode_hook(w, pol, cont, r, km, m, cx, None)
}

/// One step of an episode as an observer sees it (L6 teacher and attention, src/l6.rs): learner state before
/// (`me`, `pre_labels`, `blobs`) and after (`tr`, `km`) the step, plus ground truth `t0` / `t1` for the teacher.
pub(crate) struct Hook<'a> {
    pub me: usize,
    pub a: usize,
    pub pre_labels: &'a [Option<usize>],
    pub blobs: &'a [Vec<usize>],
    pub tr: &'a Tracker,
    pub km: &'a Kinds,
    pub t0: &'a Truth,
    pub t1: &'a Truth,
}

/// `episode_in`, calling `hook` after every step. The hook only observes: with or without it, the episode is the same.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn episode_hook<W: crate::l5::Arena>(w: &mut W, pol: usize, cont: &mut Contingency, r: &mut Rng, km: &mut Kinds, m: &mut M, mut cx: Option<&mut crate::l4::Ctx>, mut hook: Option<&mut dyn FnMut(&Hook)>) -> (Tracker, Vec<f32>, Vec<f32>, Vec<usize>) {
    let (mut prev, mut trace, mut tr) = (w.frame(), vec![0f32; NP * NP], Tracker::new());
    let mut acts = Vec::with_capacity(l1::EP_LEN);
    let (mut cur, mut bumped, mut last) = (None::<Target>, vec![false; NP * NP], None::<(usize, usize)>);
    let (mut last_tgt, mut slen) = (None::<(i8, usize)>, 0usize);
    for _ in 0..l1::EP_LEN {
        let me = argmax(&trace);
        let t0 = w.truth();
        let own0 = patch_owners(&t0);
        let bl = if pol > 0 { blobs(&prev) } else { Vec::new() };
        let pre = cx.as_ref().map(|_| crate::l4::Pre::new(me, &prev, &tr));
        let (mut of, mut still) = (Vec::new(), Vec::new());
        let (a, tq) = match pol {
            0 => (r.below(ACTIONS), None),
            1 => {
                let (b, o) = l3b::belief(me, &tr, &bl, km);
                of = o;
                still = bl.iter().filter(|b| b.iter().all(|&p| tr.labels[p].is_none())).cloned().collect();
                let explore = r.uniform() < EPS; // mirrors l3::act (same RNG draws)
                match l3::target(&b).filter(|_| !explore) {
                    None => (r.below(ACTIONS), None),
                    Some(t) => { let (a, q) = act_greedy_q(me, t); (a, Some(q)) }
                }
            }
            _ => {
                let fix1 = pol == 2;
                if let Some(q) = last.filter(|l| l.0 == me).and_then(|(pm, pa)| aim(pm, pa)) {
                    bumped[q] = true; // my move did not move "me": something is there
                }
                let own = own_patches(me, &tr);
                let (mut cs, o) = candidates(me, &tr, &bl, &own, km, fix1);
                if let (Some(c), Some(p)) = (cx.as_deref().filter(|c| c.contextual), pre.as_ref()) {
                    c.rescore(me, &mut cs, &o, p);
                }
                of = o;
                still = cs.iter().filter(|c| c.track.is_none()).map(|c| c.foot.clone()).collect();
                if update_target(&mut cur, me, &cs, &tr, fix1) {
                    bumped.fill(false);
                }
                let sal = salient(&prev);
                let occ: Vec<bool> = (0..NP * NP).map(|p| bumped[p] || (!own[p] && (sal[p] || tr.labels[p].is_some()))).collect();
                let mg = margin(&trace, me);
                m.lowmargin += (cur.is_some() && mg < MARGIN) as usize;
                let (a, pursuing) = act(me, cur.as_ref(), &occ, mg, r);
                last = pursuing.then_some((me, a));
                let tq = cur.as_ref().filter(|_| pursuing).map(|t| *t.foot.iter().min_by_key(|&&p| dist(me, p)).unwrap());
                if cur.as_ref().is_some_and(|t| aim(me, a).is_some_and(|q| t.foot.contains(&q))) {
                    cur = None; // walked into it: done with this target
                }
                (a, tq)
            }
        };
        let aim = aim(me, a);
        tr.aim = Some(aim);
        let pushed = w.step(a);
        acts.push(a);
        let next = w.frame();
        let vis = see(crate::l5::mode::<W>(), &prev, &next);
        let pmi: Vec<f32> = vis.sym.iter().map(|&f| cont.pmi(a, f)).collect();
        let new_trace = carry(&trace, &vis.d, &pmi);
        cont.learn(a, &vis.sym);
        if pol > 0 {
            for f in still.iter().filter(|f| aim.is_some_and(|q| f.contains(&q))) {
                km.still = (km.still.0 + 1, km.still.1 + f.iter().any(|&p| moving(vis.d[p])) as usize);
            }
        }
        let before: Vec<(usize, usize)> = of.iter().map(|&(i, _)| (tr.tracks[i].contact, tr.tracks[i].contact_moved)).collect();
        let t1 = w.truth();
        let pre_labels = hook.is_some().then(|| tr.labels.clone());
        tr.step(&vis, &new_trace, me, &next, &patch_owners(&t1), &l2::homes(&t1));
        if pol > 0 {
            km.learn(&of, &before, &tr.tracks);
        }
        if let (Some(c), Some(p)) = (cx.as_deref_mut(), pre.as_ref()) {
            c.post(p, me, a, &vis, &mut tr, &of, &still, &own0, &t0, &t1, &next);
        }
        if let (Some(h), Some(pl)) = (hook.as_deref_mut(), pre_labels.as_ref()) {
            h(&Hook { me, a, pre_labels: pl, blobs: &bl, tr: &tr, km: &*km, t0: &t0, t1: &t1 });
        }
        // ---- scoring (ground truth) ----
        let sc = &mut m.sc;
        sc.steps += 1;
        sc.pushes += pushed.is_some() as usize;
        for (i, v) in [&t1.blocks, &t1.distractors, &t1.items].into_iter().enumerate() {
            sc.contacts[i] += v.iter().any(|&o| touching(t1.body, o)) as usize;
        }
        if a != NOOP {
            sc.frames += 1;
            let (h, s) = (Truth::home(t1.body), argmax(&new_trace));
            sc.hits += ((s % NP).abs_diff(h.0) <= 1 && (s / NP).abs_diff(h.1) <= 1) as usize;
            let ahead = neighbor(cell(t0.body), a);
            for (i, v) in [&t0.blocks, &t0.distractors, &t0.items].into_iter().enumerate() {
                m.dir[i] += v.iter().any(|&o| cell(o) == ahead) as usize;
            }
        }
        m.near += (t1.items.iter().chain(&t0.items).any(|&o| touching(t0.body, o))) as usize;
        match tq {
            Some(q) => {
                let id = own0[q];
                m.pursue += 1;
                m.tgt[if id < 0 { 4 } else { t0.kind(id) }] += 1;
                if let Some((pid, pq)) = last_tgt {
                    m.sw += (pid != id || (id < 0 && dist(pq, q) > 2)) as usize;
                }
                if last_tgt.is_some_and(|(pid, pq)| pid == id && dist(pq, q) <= 2) {
                    slen += 1;
                } else {
                    if slen > 0 { m.streaks.push(slen); }
                    slen = 1;
                }
                last_tgt = Some((id, q));
            }
            None => {
                if slen > 0 { m.streaks.push(slen); }
                (slen, last_tgt) = (0, None);
            }
        }
        (trace, prev) = (new_trace, next);
    }
    if slen > 0 {
        m.streaks.push(slen);
    }
    match pol {
        1 => km.consolidate(&tr.tracks),
        2 | 3 => km.consolidate(&tr.tracks.iter().filter(|t| t.frames >= MIN_OBS).cloned().collect::<Vec<Track>>()),
        _ => {}
    }
    if let Some(c) = cx {
        c.end(&tr.tracks);
    }
    (tr, trace, prev, acts)
}

struct R {
    m: M,
    cl: l2::SeedResult,
    first: Option<usize>,
    kinds: usize,
    km: Kinds,
}

fn arm(seed: u64, pol: usize, mut cont: Contingency) -> R {
    let mut r = Rng::new(seed ^ 0x0013_A3F0); // same action RNG and worlds as L3 / L3b
    let (mut m, mut all, mut km, mut first) = (M::default(), Vec::new(), Kinds::default(), None);
    let (mut cov, mut pur) = ([(0usize, 0usize); 4], [(0usize, 0usize); 5]);
    for ep in 0..25u64 {
        let tr = episode(World::new(2_000_000 + seed * 1000 + ep), pol, &mut cont, &mut r, &mut km, &mut m, None);
        l2::tally(&tr, &mut cov, &mut pur);
        all.extend(tr.tracks);
        if first.is_none() && all.iter().filter(|t| t.frames >= 20).count() >= 4 && l2::cluster(seed, &all, cov, pur).pushable {
            first = Some((ep as usize + 1) * l1::EP_LEN);
        }
    }
    R { m, cl: l2::cluster(seed, &all, cov, pur), first, kinds: km.protos.len(), km }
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

pub(crate) fn per_k(n: usize, m: &M) -> f32 {
    1000.0 * n as f32 / m.sc.steps as f32
}

fn table(seeds: &[u64], rs: &[Vec<R>]) {
    println!("\nseeds {seeds:?}, mean [min,max] over seeds\n| policy | contacts/1k: block | distractor | static | directed contacts/1k: block | distractor | static | pushes/1k | self-loc | ARI | pushable | first discovery (steps, per seed) | switches/100 | mean streak | near-item/1k | kinds at end |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (i, name) in POL.iter().enumerate() {
        let col = |f: &dyn Fn(&R) -> f32| stats(&rs.iter().map(|r| f(&r[i])).collect::<Vec<_>>());
        let firsts: Vec<String> = rs.iter().map(|r| r[i].first.map_or("never".into(), |s| s.to_string())).collect();
        let (sw, st) = if i == 0 { ("n/a".into(), "n/a".into()) } else { (col(&|a| 100.0 * a.m.sw as f32 / a.m.sc.steps as f32), col(&|a| a.m.streaks.iter().sum::<usize>() as f32 / a.m.streaks.len().max(1) as f32)) };
        println!(
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}/{} | {} | {sw} | {st} | {} | {} |",
            col(&|a| per_k(a.m.sc.contacts[0], &a.m)),
            col(&|a| per_k(a.m.sc.contacts[1], &a.m)),
            col(&|a| per_k(a.m.sc.contacts[2], &a.m)),
            col(&|a| per_k(a.m.dir[0], &a.m)),
            col(&|a| per_k(a.m.dir[1], &a.m)),
            col(&|a| per_k(a.m.dir[2], &a.m)),
            col(&|a| per_k(a.m.sc.pushes, &a.m)),
            col(&|a| a.m.sc.hits as f32 / a.m.sc.frames as f32),
            col(&|a| a.cl.ari as f32),
            rs.iter().filter(|r| r[i].cl.pushable).count(),
            rs.len(),
            firsts.join(", "),
            col(&|a| per_k(a.m.near, &a.m)),
            col(&|a| a.kinds as f32),
        );
    }
    let lm: Vec<String> = rs.iter().map(|r| format!("{:.1}%", 100.0 * r[2].m.lowmargin as f32 / r[2].m.sc.steps as f32)).collect();
    for (r, s) in rs.iter().zip(seeds) {
        let ks: Vec<String> = r[2].km.protos.iter().map(|p| format!("[{:.2} {:.2} {:.2}] {}tr {}/{}", p.c[0], p.c[1], p.c[2], p.tracks, p.k, p.n)).collect();
        println!("L3c kinds seed {s}: still {}/{}; {}", r[2].km.still.1, r[2].km.still.0, ks.join("; "));
    }
    for i in [0, 2] { println!("{} clusters | seed | cluster | n | trace | moving | P(move|no contact) | P(move|contact) | true composition |", POL[i]); rs.iter().flat_map(|r| &r[i].cl.table).for_each(|l| println!("{l}")); }
    for p in 1..POL.len() { let tt: Vec<String> = rs.iter().map(|r| format!("{:?}", r[p].m.tgt)).collect(); println!("{} pursuit steps by true target type [body block dist static bg] per seed: {}", POL[p], tt.join(" ")); }
    println!("L3c steps with a target but low self margin (random move), per seed: {}", lm.join(", "));
}

/// `new`: the verdict sets 10-12 and 13-15, run once. Otherwise the dev set 1-3.
pub fn main(new: bool) {
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![10, 11, 12], vec![13, 14, 15]] } else { vec![vec![1, 2, 3]] };
    println!("L3c, cells, directed contact; L1 training (random), then 25 fresh worlds x {} steps per policy. MIN_OBS {MIN_OBS}, T_OUT {T_OUT}, MARGIN {MARGIN}, EPS {EPS}.", l1::EP_LEN);
    let all: Vec<Vec<Vec<R>>> = sets.iter().map(|s| run(s)).collect();
    for (s, rs) in sets.iter().zip(&all) {
        table(s, rs);
    }
    if new {
        // Pre-registered: L3c wins iff pushable on more of the 6 seeds than random AND directed block contacts/1k
        // (mean over a set) above random's on both sets.
        let found = |p: usize| all.iter().flatten().filter(|r| r[p].cl.pushable).count();
        let dirb = |rs: &[Vec<R>], p: usize| rs.iter().map(|r| per_k(r[p].m.dir[0], &r[p].m)).sum::<f32>() / rs.len() as f32;
        let both = all.iter().all(|rs| dirb(rs, 2) > dirb(rs, 0));
        println!("\nverdict: pushable L3c {}/6 vs random {}/6; directed block/1k L3c vs random per set: {}; L3c WINS: {}", found(2), found(0), all.iter().map(|rs| format!("{:.1} vs {:.1}", dirb(rs, 2), dirb(rs, 0))).collect::<Vec<_>>().join(", "), found(2) > found(0) && both);
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::N_OBJECTS;

    fn body_tracker(me: usize) -> Tracker {
        let mut tr = Tracker::new();
        tr.labels[me] = Some(0);
        tr.tracks.push(Track { frames: 50, owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        tr
    }

    #[test]
    fn own_body_exclusion_keeps_a_merged_item_as_candidate() {
        let me = 5 * NP + 5;
        let tr = body_tracker(me);
        let own = own_patches(me, &tr);
        let bl = vec![vec![me, me + 1]]; // item next to the body: one salient blob, holding a tracked patch
        let (cs, _) = candidates(me, &tr, &bl, &own, &mut Kinds::default(), true);
        assert_eq!(cs.iter().map(|c| (c.foot.clone(), c.track)).collect::<Vec<_>>(), vec![(vec![me + 1], None)]);
        let (cs, _) = candidates(me, &tr, &bl, &own, &mut Kinds::default(), false);
        assert!(cs.is_empty(), "without fix 1 the merged item is dropped (L3 filter)");
    }

    #[test]
    fn target_persists_until_contact_or_timeout() {
        let me = 5 * NP + 5;
        let tr = body_tracker(me);
        let item = vec![Cand { foot: vec![me + 3], n: 0, k: 0, track: None }];
        let mut cur = None;
        assert!(update_target(&mut cur, me, &item, &tr, true));
        // the item vanishes from view (e.g. merged): the target is kept where it was
        for _ in 0..T_OUT {
            assert!(!update_target(&mut cur, me, &[], &tr, true));
            assert_eq!(cur.as_ref().unwrap().foot, vec![me + 3]);
        }
        // a more uncertain thing appears: still kept until timeout, then dropped
        let other = vec![Cand { foot: vec![me - NP], n: 0, k: 0, track: None }];
        assert!(update_target(&mut cur, me, &other, &tr, true));
        assert_eq!(cur.as_ref().unwrap().foot, vec![me - NP]);
        // without persistence a new pick happens every step
        assert!(update_target(&mut cur, me, &item, &tr, false));
        assert_eq!(cur.as_ref().unwrap().foot, vec![me + 3]);
        // contact: acting into the target clears it (in `episode`); the policy walks into it when adjacent
        let occ = vec![false; NP * NP];
        let t = Target { foot: vec![me + 1], track: None, age: 0 };
        assert_eq!(aim(me, step(me, &t.foot, &occ)), Some(me + 1));
    }

    #[test]
    fn detour_when_greedy_step_is_blocked() {
        let me = 5 * NP + 5;
        let mut occ = vec![false; NP * NP];
        assert_eq!(step(me, &[me + 3], &occ), 3, "free: greedy right");
        occ[me + 1] = true;
        let a = step(me, &[me + 3], &occ);
        assert!(a == 0 || a == 1, "blocked right: perpendicular detour, got {a}");
        // walled in on three sides: back out
        occ[me - NP] = true;
        occ[me + NP] = true;
        assert_eq!(step(me, &[me + 3], &occ), 2);
        // the target itself is never an obstacle
        assert_eq!(step(me, &[me + 1], &occ), 3);
    }

    #[test]
    fn policy_uses_learner_state_only() {
        let me = 5 * NP + 5;
        let mut tr = body_tracker(me);
        tr.labels[2 * NP + 2] = Some(1);
        tr.tracks.push(Track { frames: 40, moved: 3, free: 39, contact: 1, owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        let bl = vec![vec![me, me + 1], vec![8 * NP + 8]];
        let view = |tr: &Tracker| {
            let own = own_patches(me, tr);
            let (cs, of) = candidates(me, tr, &bl, &own, &mut Kinds::default(), true);
            let mut cur = None;
            update_target(&mut cur, me, &cs, tr, true);
            let occ = vec![false; NP * NP];
            let a = act(me, cur.as_ref(), &occ, 3.0, &mut Rng::new(4));
            (cs.iter().map(|c| (c.foot.clone(), c.n, c.k, c.track)).collect::<Vec<_>>(), of, a)
        };
        let before = view(&tr);
        tr.tracks[1].owner[3] = 99; // ground-truth fields of the tracker
        tr.tracks[0].owner[1] = 7;
        tr.cover.push((0, Some(0)));
        assert_eq!(view(&tr), before);
        assert_eq!(before.0.len(), 3, "track, merged item, far blob");
        tr.tracks[1].contact = 0; // fix 2: a track never met by my push is low-evidence
        assert_eq!(view(&tr).0.len(), 2);
        tr.tracks[1] = Track { frames: MIN_OBS - 1, contact: 1, owner: vec![0; N_OBJECTS + 1], ..Default::default() };
        assert_eq!(view(&tr).0.len(), 2, "too young");
    }
}
