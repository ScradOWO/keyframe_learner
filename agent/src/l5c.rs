//! L5c: still objects as plannable things. The l5fair protocol (arm-independent ground-truth goals, one learner
//! snapshot per arm, GOAL_STEPS steps, paired McNemar), plus a fifth arm, L5c (`l5::run_arm` arm 4).
//!
//! L5c = L5, except for an object it has no usable kind for:
//! - Representation: at goal time, if no track holds the goal patch, an untracked salient blob holding it
//!   (`l3::blobs` on the learner's last frame, own body patches removed) is the goal object, of unknown kind. Its
//!   position is the goal patch; a still thing stays put. A track with no kind yet (younger than MIN_OBS), or a kind
//!   with no free-push evidence, is unknown too.
//! - Optimism rule (fixed before the verdict): the kind prior per context c (beyond free / occupied) is the pooled
//!   Laplace rate pi_c over all of the learner's contacts so far (every policy kind's L4 counts plus the "still
//!   thing" counts). The object's own push outcomes (n, k) update Beta(S*pi_c, S*(1-pi_c)) to
//!   Beta(S*pi_c + k, S*(1-pi_c) + n - k); the planner uses mean + 1 sd. A push is planned iff that exceeds 0.5
//!   (L5's threshold, in `l5::plan`). S = 2.
//! - After a planned push of an unknown object, the outcome is observed: moved = a track was adopted / moved, or
//!   the patch the push should have put it on turned salient. Moved: the object is there (and, once the tracker
//!   catches it, has a track and later a kind: known). Not moved: its own count lowers its pushability, and L5's
//!   executor sees the failed prediction and replans.
//!
//! Pre-registered (written before the verdict seeds were run; dev = seeds 1-3, L5c iteration allowed there):
//! verdict sets 34-36 and 37-39, run once. Win: L5c's pooled success rate beats greedy's on both verdict sets, AND
//! the McNemar exact test pooled over both sets has L5c-only successes > greedy-only successes with p < 0.05.
//! L5c vs L5 is reported, not part of the win.
//!
//! `subpixel` (written before its verdict seeds were run; dev = seeds 1-3): the same protocol in the subpixel room, L1b
//! vote vision. Goal: a true block's home patch (center within that 4x4 patch) onto a target patch 2-5 away that
//! `l5fair::oracle_sub` reaches within 120 steps (`l5fair::fair_goal_sub`). Changes behind the flag, set on dev:
//! the executor re-issues a step up to 4 times while (me, object) is still on its way; L5c ignores kinds (every
//! goal object is unknown: pooled prior + own pushes) and does not treat patches next to "me" as obstacles.
//! Verdict sets 40-42 and 43-45, run once; same win rule.

use crate::l1::NP;
use crate::l2::Tracker;
use crate::l3::{MAX_THING, salient};
use crate::l4::Ctx;
use crate::l5::{Out, rate, shift};
use crate::l5fair::{cause, mcnemar, pct, seed_run};
use crate::stats;

pub const S: f32 = 2.0; // strength (pseudo-pushes) of the kind prior on one unknown object
const ARMS: [&str; 5] = ["random", "greedy (no model)", "L5 plan (learned model)", "oracle (ground truth)", "L5c (still objects, optimistic)"];
const SHOW: [usize; 5] = [0, 1, 2, 4, 3];
const CAUSES: [&str; 8] = [
    "no plan at start: no track and no still blob on the object",
    "no plan at start: kind not pushable (known kind, or prior too low)",
    "no plan at start: other (occupancy / self estimate)",
    "self-estimate error",
    "distractor interference",
    "object-estimate error (no distractor)",
    "plan found, prediction failed",
    "ran out of steps (no failed prediction)",
];

/// Learner state only: the goal patch lies in a small blob of salient patches, counting neither the view's
/// outer ring (L4's fixed room prior; a thing by the wall would otherwise merge into the room), nor my own body,
/// nor tracked patches.
pub fn still_object(obj: usize, own: &[bool], tr: &Tracker, prev: &[f32]) -> bool {
    let sal = salient(prev);
    let ring = |p: usize| p % NP == 0 || p / NP == 0 || p % NP == NP - 1 || p / NP == NP - 1;
    let ok = |p: usize| sal[p] && !ring(p) && !own[p] && tr.labels[p].is_none();
    if !ok(obj) {
        return false;
    }
    let (mut seen, mut stack, mut n) = (vec![false; NP * NP], vec![obj], 0);
    seen[obj] = true;
    while let Some(p) = stack.pop() {
        n += 1;
        for d in [(0, -1), (0, 1), (-1, 0), (1, 0)] {
            if let Some(q) = shift(p, d).filter(|&q| ok(q) && !seen[q]) {
                seen[q] = true;
                stack.push(q);
            }
        }
    }
    n <= MAX_THING
}

/// Pooled (contacts, moves) per context over every contact the learner has made: all policy kinds plus still things.
pub fn pooled(cx: &Ctx) -> [(usize, usize); 2] {
    std::array::from_fn(|c| cx.pk.iter().map(|k| k[c]).chain([cx.pstill[c]]).fold((0, 0), |a, x| (a.0 + x.0, a.1 + x.1)))
}

/// Optimistic P(move): mean + z sd of Beta(S*pi + k, S*(1-pi) + n - k), pi the Laplace rate of the prior counts.
/// z = 1 (L8 momentum world: 2, see src/l8.rs).
pub fn optimistic(prior: (usize, usize), (n, k): (usize, usize), z: f32) -> f32 {
    let pi = rate(prior);
    let (a, b) = (S * pi + k as f32, S * (1.0 - pi) + (n - k) as f32);
    a / (a + b) + z * (a * b / ((a + b).powi(2) * (a + b + 1.0))).sqrt()
}

/// One unknown-kind object's push evidence. Learner state only.
#[derive(Clone, Debug, Default)]
pub struct Unknown {
    pub prior: [(usize, usize); 2],
    pub own: [(usize, usize); 2],
    pending: Option<(usize, usize, usize)>, // (object patch before, predicted patch after, context)
    pub tries: usize,
    pub moved: usize,
    pub bold: bool,    // L8 momentum world: mean + 2 sd instead of mean + 1 sd
    pub patient: bool, // subpixel: the executor is still waiting on this push, so "not moved yet" is no outcome
}

impl Unknown {
    pub fn new(cx: &Ctx) -> Unknown {
        Unknown { prior: pooled(cx), ..Default::default() }
    }
    pub fn p(&self) -> [f32; 2] {
        let z = if self.bold { 2.0 } else { 1.0 };
        [optimistic(self.prior[0], self.own[0], z), optimistic(self.prior[1], self.own[1], z)]
    }
    /// A push of the object at `obj` was just planned, predicted to put it on `pred`; `ctx` 1 = beyond occupied.
    pub fn attempt(&mut self, obj: usize, pred: usize, ctx: usize) {
        self.pending = Some((obj, pred, ctx));
        self.tries += 1;
    }
    /// Observes the last attempt's outcome from the object estimate now (`obj`, `tracked`) and this frame's
    /// saliency. Returns the new object patch when it moved but no track follows it yet.
    pub fn resolve(&mut self, obj: usize, tracked: bool, sal: &[bool]) -> Option<usize> {
        let (o0, pred, c) = self.pending.take()?;
        let moved = obj != o0 || (!tracked && sal[pred]);
        if !moved && self.patient {
            self.pending = Some((o0, pred, c));
            return None;
        }
        let d = &mut self.own[c];
        (d.0, d.1) = (d.0 + 1, d.1 + moved as usize);
        self.moved += moved as usize;
        (moved && obj == o0).then_some(pred)
    }
}

/// Prints one set's tables; returns (per-arm successes, goals, McNemar L5c vs greedy b, c).
fn table(seeds: &[u64], rs: &[(Vec<[Out; 5]>, usize)]) -> ([usize; 5], usize, usize, usize) {
    let all: Vec<&[Out; 5]> = rs.iter().flat_map(|r| r.0.iter()).collect();
    let n = all.len();
    println!("\nseeds {seeds:?}: {n} goals in {} worlds (true block, oracle-reachable target 2-5 cells away)", rs.iter().map(|r| r.1).sum::<usize>());
    println!("| arm | success (pooled) | success per seed, mean [min,max] | steps to success | self-loc |\n|---|---|---|---|---|");
    let mut succ = [0; 5];
    for &i in &SHOW {
        let (s, st, h, f) = all.iter().fold((0, 0, 0, 0), |a, o| (a.0 + o[i].success, a.1 + o[i].steps, a.2 + o[i].hits, a.3 + o[i].frames));
        succ[i] = s;
        let per = stats(&rs.iter().map(|r| pct(r.0.iter().map(|o| o[i].success).sum(), r.0.len())).collect::<Vec<_>>());
        println!("| {} | {s}/{n} = {:.1}% | {per} | {:.1} | {:.1}% |", ARMS[i], pct(s, n), st as f32 / s.max(1) as f32, pct(h, f));
    }
    let disc = |x: usize, y: usize| (all.iter().filter(|o| o[x].success == 1 && o[y].success == 0).count(), all.iter().filter(|o| o[x].success == 0 && o[y].success == 1).count());
    let (b, c) = disc(4, 1);
    println!("McNemar L5c vs greedy: b (L5c only) = {b}, c (greedy only) = {c}, exact p = {:.4}", mcnemar(b, c));
    let (b2, c2) = disc(4, 2);
    println!("McNemar L5c vs L5: b (L5c only) = {b2}, c (L5 only) = {c2}, exact p = {:.4}", mcnemar(b2, c2));
    let (pp, pw, sp, ut, um) = all.iter().fold((0, 0, 0, 0, 0), |a, o| (a.0 + o[4].pushes_pred, a.1 + o[4].pushes_wrong, a.2 + o[4].surprises, a.3 + o[4].upush[0], a.4 + o[4].upush[1]));
    println!("L5c: predicted pushes {pp}, wrong {:.1}%, surprises (replans) / goal {:.2}; optimistic pushes on unknown-kind objects {ut}, of which moved {um}; goals with >= 1 such push {}", pct(pw, pp), sp as f32 / n.max(1) as f32, all.iter().filter(|o| o[4].upush[0] > 0).count());
    let by = |st: u8| {
        let g: Vec<_> = all.iter().filter(|o| o[4].start == st).collect();
        format!("{} goals, L5c success {}, greedy success {}", g.len(), g.iter().map(|o| o[4].success).sum::<usize>(), g.iter().map(|o| o[1].success).sum::<usize>())
    };
    println!("L5c by state at goal time: first plan found: {}; no object: {}; kind not pushable: {}; no plan, other: {}", by(0), by(1), by(2), by(3));
    let fails: Vec<_> = all.iter().filter(|o| o[4].success == 0).collect();
    println!("| L5c failure cause (first thing that went wrong) | goals | share of L5c failures | of which greedy succeeded |\n|---|---|---|---|");
    for (k, name) in CAUSES.iter().enumerate() {
        let f: Vec<_> = fails.iter().filter(|o| cause(&o[4]) == k).collect();
        println!("| {name} | {} | {:.1}% | {} |", f.len(), pct(f.len(), fails.len()), f.iter().filter(|o| o[1].success == 1).count());
    }
    let st = fails.iter().filter(|o| o[4].upush[0] > 0 && o[4].upush[1] == 0).count();
    println!("L5c failures where every optimistic push failed (object judged static): {st}; failures with an optimistic push that moved it: {}", fails.iter().filter(|o| o[4].upush[1] > 0).count());
    (succ, n, b, c)
}

/// `new`: the verdict sets 34-36 and 37-39 (`sub`: 40-42 and 43-45), run once. Otherwise the dev set 1-3.
/// `sub`: the subpixel world (`SubWorld`, L1b vote vision); goals in `l5fair::fair_goal_sub`, 120 steps.
pub fn main(new: bool, sub: bool, v2: bool) {
    if sub && v2 {
        return main_v2(new);
    }
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = match (new, sub) {
        (true, false) => vec![vec![34, 35, 36], vec![37, 38, 39]],
        (true, true) => vec![vec![40, 41, 42], vec![43, 44, 45]],
        _ => vec![vec![1, 2, 3]],
    };
    if sub {
        println!("L5c, subpixel: l5fair protocol (ground-truth goals: a true block's home patch onto an oracle-solved target patch 2-5 away, {} steps, one learner snapshot per arm) plus L5c (Beta prior strength S = {S}, mean + 1 sd > 0.5), executor patience {}.", crate::l5::SUB_GOAL_STEPS, 4);
    } else {
        println!("L5c, cells: l5fair protocol (ground-truth goals, 60 steps, one learner snapshot per arm) plus L5c: still salient blobs as unknown-kind objects, optimistic push model (Beta prior strength S = {S}, mean + 1 sd > 0.5).");
    }
    let run = |x: u64| if sub { seed_run::<5, crate::pixel::SubWorld>(x, &[0, 1, 2, 3, 4]) } else { seed_run::<5, crate::pixel::World>(x, &[0, 1, 2, 3, 4]) };
    let all: Vec<Vec<(Vec<[Out; 5]>, usize)>> = sets.iter().map(|s| std::thread::scope(|sc| s.iter().map(|&x| sc.spawn(move || run(x))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect())).collect();
    let t: Vec<_> = sets.iter().zip(&all).map(|(s, rs)| table(s, rs)).collect();
    if new {
        // Pre-registered (module doc).
        let per_set = t.iter().all(|(s, n, _, _)| pct(s[4], *n) > pct(s[1], *n));
        let (b, c) = t.iter().fold((0, 0), |a, x| (a.0 + x.2, a.1 + x.3));
        let p = mcnemar(b, c);
        println!(
            "\nverdict: L5c vs greedy per set: {}; pooled McNemar b = {b}, c = {c}, p = {p:.4}; L5c WINS: {}",
            t.iter().map(|(s, n, _, _)| format!("{:.1}% vs {:.1}%", pct(s[4], *n), pct(s[1], *n))).collect::<Vec<_>>().join(", "),
            per_set && b > c && p < 0.05
        );
        let rows: Vec<_> = all.iter().flatten().flat_map(|r| r.0.iter()).collect();
        let (b2, c2) = (rows.iter().filter(|o| o[4].success == 1 && o[2].success == 0).count(), rows.iter().filter(|o| o[4].success == 0 && o[2].success == 1).count());
        println!("pooled L5c vs L5: b (L5c only) = {b2}, c (L5 only) = {c2}, p = {:.4}", mcnemar(b2, c2));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

/// `l5c subpixel v2 [new]`: L5c (arm 4) vs L5c + perception v2 (arm 5, src/percept.rs), same goals, one learner
/// snapshot per arm, greedy for context. Dev = 1-3 (all v2 settings fixed there); verdict sets 49-51 and 52-54, run
/// once. Win (fixed before the verdict): L5c+v2 beats L5c on both sets, AND pooled McNemar (v2-only successes >
/// L5c-only) has p < 0.05.
fn main_v2(new: bool) {
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![49, 50, 51], vec![52, 53, 54]] } else { vec![vec![1, 2, 3]] };
    println!("L5c vs L5c + perception v2, subpixel, l5fair protocol ({} steps).", crate::l5::SUB_GOAL_STEPS);
    let names = [(1, "greedy (no model)"), (4, "L5c"), (5, "L5c + perception v2")];
    let mut t = Vec::new();
    for s in &sets {
        let rs: Vec<(Vec<[Out; 6]>, usize)> = std::thread::scope(|sc| s.iter().map(|&x| sc.spawn(move || seed_run::<6, crate::pixel::SubWorld>(x, &[1, 4, 5]))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        let all: Vec<&[Out; 6]> = rs.iter().flat_map(|r| r.0.iter()).collect();
        let n = all.len();
        println!("\nseeds {s:?}: {n} goals\n| arm | success (pooled) | per seed, mean [min,max] | self-loc |\n|---|---|---|---|");
        for &(i, name) in &names {
            let (sc, h, f) = all.iter().fold((0, 0, 0), |a, o| (a.0 + o[i].success, a.1 + o[i].hits, a.2 + o[i].frames));
            let per = stats(&rs.iter().map(|r| pct(r.0.iter().map(|o| o[i].success).sum(), r.0.len())).collect::<Vec<_>>());
            println!("| {name} | {sc}/{n} = {:.1}% | {per} | {:.1}% |", pct(sc, n), pct(h, f));
        }
        let b = all.iter().filter(|o| o[5].success == 1 && o[4].success == 0).count();
        let c = all.iter().filter(|o| o[5].success == 0 && o[4].success == 1).count();
        println!("McNemar v2 vs L5c: b (v2 only) = {b}, c (L5c only) = {c}, p = {:.4}", mcnemar(b, c));
        println!("| failure cause (first thing that went wrong) | L5c | L5c + v2 |\n|---|---|---|");
        for (k, name) in CAUSES.iter().enumerate() {
            let f = |i: usize| all.iter().filter(|o| o[i].success == 0 && cause(&o[i]) == k).count();
            println!("| {name} | {} | {} |", f(4), f(5));
        }
        let sv = |i: usize| all.iter().map(|o| o[i].success).sum::<usize>();
        t.push((sv(4), sv(5), n, b, c));
    }
    if new {
        let both = t.iter().all(|&(a, v, _, _, _)| v > a);
        let (b, c) = t.iter().fold((0, 0), |a, x| (a.0 + x.3, a.1 + x.4));
        let p = mcnemar(b, c);
        println!("\nverdict: per set L5c+v2 vs L5c: {}; pooled McNemar b = {b}, c = {c}, p = {p:.4}; L5c+v2 WINS: {}", t.iter().map(|x| format!("{:.1}% vs {:.1}%", pct(x.1, x.2), pct(x.0, x.2))).collect::<Vec<_>>().join(", "), both && b > c && p < 0.05);
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l5::{Exec, Model, plan};

    const RIGHT: usize = 3;
    fn at(x: usize, y: usize) -> usize {
        y * NP + x
    }
    fn model(p: [f32; 2]) -> Model {
        Model { mv: [Some((0, -1)), Some((0, 1)), Some((-1, 0)), Some((1, 0)), None], p, roll: [0.0; 2] }
    }
    /// A prior where most pushes into free space failed: without optimism, nothing would be pushed.
    fn unknown() -> Unknown {
        Unknown { prior: [(100, 35), (100, 5)], ..Default::default() }
    }

    /// A gray frame with a bright outer ring (the room's walls) and red patches at `red`.
    fn frame(red: &[usize]) -> Vec<f32> {
        use crate::pixel::PX;
        let mut f = vec![0.5f32; crate::pixel::FRAME];
        for y in 0..PX {
            for x in 0..PX {
                let p = y / crate::l1::P * NP + x / crate::l1::P;
                let (px, py) = (p % NP, p / NP);
                let c = if red.contains(&p) { [1.0, 0.0, 0.0] } else if px == 0 || py == 0 || px == NP - 1 || py == NP - 1 { [0.9, 0.9, 0.9] } else { [0.5; 3] };
                f[(y * PX + x) * 3..(y * PX + x) * 3 + 3].copy_from_slice(&c);
            }
        }
        f
    }

    #[test]
    fn a_still_blob_becomes_a_plannable_object() {
        let obj = at(6, 5);
        let mut tr = Tracker::new();
        let own: Vec<bool> = (0..NP * NP).map(|p| p == at(5, 5)).collect();
        assert!(still_object(obj, &own, &tr, &frame(&[obj])));
        assert!(still_object(at(1, 5), &own, &tr, &frame(&[at(1, 5)])), "by the wall: the ring is the room, not part of the thing");
        assert!(!still_object(obj, &own, &tr, &frame(&[])), "nothing salient there");
        assert!(!still_object(at(5, 5), &own, &tr, &frame(&[at(5, 5)])), "my own body is not an object");
        let big: Vec<usize> = (3..10).map(|x| at(x, 7)).collect();
        assert!(!still_object(at(6, 7), &own, &tr, &frame(&big)), "a blob larger than MAX_THING is not a thing");
        let u = unknown();
        assert!(rate(u.prior[0]) < 0.5 && u.p()[0] > 0.5 && u.p()[1] < 0.5, "optimistic when free, not when occupied: {:?}", u.p());
        let p = plan(at(5, 5), obj, at(8, 5), &vec![false; NP * NP], &model(u.p())).expect("plannable");
        assert_eq!(p.iter().filter(|s| s.push).count(), 2);
        tr.labels[obj] = Some(0);
        assert!(!still_object(obj, &own, &tr, &frame(&[obj])), "a tracked patch is not a still blob");
    }

    #[test]
    fn an_optimistic_push_is_attempted_on_an_unknown_object() {
        let (me, obj, goal) = (at(5, 5), at(6, 5), at(8, 5));
        let mut u = unknown();
        let mut ex = Exec::default();
        assert_eq!(ex.act(me, obj, goal, &vec![false; NP * NP], &model(u.p())), Some(RIGHT));
        assert!(ex.plan.front().is_some_and(|s| s.push), "the next step pushes too");
        u.attempt(obj, at(7, 5), 0);
        // it moved: the predicted patch turned salient, no track yet; the object is placed there, pushability rises
        let p0 = u.p()[0];
        let mut sal = vec![false; NP * NP];
        sal[at(7, 5)] = true;
        assert_eq!(u.resolve(obj, false, &sal), Some(at(7, 5)));
        assert!(u.p()[0] > p0 && (u.tries, u.moved) == (1, 1));
        // a track followed it: moved, and the track already gives its place
        u.attempt(at(7, 5), at(8, 5), 0);
        assert_eq!(u.resolve(at(8, 5), true, &vec![false; NP * NP]), None);
        assert_eq!(u.own[0], (2, 2));
    }

    #[test]
    fn a_failed_push_lowers_pushability_and_replans() {
        let (me, obj, goal) = (at(5, 5), at(6, 5), at(8, 5));
        let occ = vec![false; NP * NP];
        let mut u = unknown();
        let mut ex = Exec::default();
        assert_eq!(ex.act(me, obj, goal, &occ, &model(u.p())), Some(RIGHT));
        u.attempt(obj, at(7, 5), 0);
        // nothing moved: I am where I was, the object too, nothing new is salient
        let p0 = u.p()[0];
        assert_eq!(u.resolve(obj, false, &vec![false; NP * NP]), None);
        assert!(u.p()[0] < p0 && u.p()[0] <= 0.5, "judged more likely static: {} -> {}", p0, u.p()[0]);
        let a = ex.act(me, obj, goal, &occ, &model(u.p()));
        assert_eq!((ex.surprises, ex.push_fails, ex.plans), (1, 1, 2), "failed prediction -> replan");
        assert_eq!(a, None, "and no push is planned any more");
    }

    #[test]
    fn l5c_uses_learner_state_only() {
        // Structural: `still_object`, `pooled`, `optimistic` and `Unknown` take no `World`/`Truth`; the prior comes
        // from the learner's counts. Behavioral: ground-truth fields of the tracker do not change the representation.
        let mut cx = Ctx::default();
        cx.pk = vec![[(10, 9), (5, 0)], [(4, 0), (2, 1)]];
        cx.pstill = [(6, 0), (1, 0)];
        assert_eq!(pooled(&cx), [(20, 9), (8, 1)]);
        assert_eq!(Unknown::new(&cx).prior, pooled(&cx));
        let (obj, mut tr) = (at(6, 5), Tracker::new());
        let own = vec![false; NP * NP];
        let before = still_object(obj, &own, &tr, &frame(&[obj]));
        assert!(before);
        tr.cover.push((3, Some(1)));
        tr.tracks.push(crate::l2::Track { owner: vec![7; crate::pixel::N_OBJECTS + 1], ..Default::default() });
        assert_eq!(still_object(obj, &own, &tr, &frame(&[obj])), before);
        let src = include_str!("l5c.rs");
        let body = &src[..src.find("fn table").unwrap()];
        assert!(!body.contains("World") && !body.contains("Truth") && !body.contains("truth("), "learner-side code reads no ground truth");
    }
}
