//! L5 fair re-test: goals sampled independently of every arm, paired comparison of L5 against greedy.
//!
//! Same life per seed as `l5` (L1 training, 25 L4 worlds, then WORLDS goal worlds, one L4 episode each before
//! the goal), with these changes:
//!
//! - Goal sampling uses ground truth only and no arm: a TRUE block, and a target cell 2-5 (Manhattan) from it that
//!   a ground-truth push plan (`l5::oracle`) can reach. Drawn with a fixed goal RNG. Scoring stays on ground truth;
//!   the arms act on learner state only. The L5 arm adopts the learner's track on the object's patch (and its kind)
//!   when it has one; without a pushable kind its model predicts no push, so it finds no plan.
//! - Every arm starts from one learner-state snapshot (`Mind`, cloned per arm; the world is rebuilt by replay).
//!   No arm's learning lives on: the learner advances only through the L4 episodes, so later goals and learner
//!   states never depend on any arm.
//! - Arms: random, greedy (no model), L5 (learned model), oracle (ground truth, context only).
//! - Metric: success within GOAL_STEPS, steps to success, and a paired McNemar exact test of L5 vs greedy.
//! - L5 failures are bucketed by the first thing that went wrong (see `cause`).
//!
//! Pre-registered (written before the verdict seeds were run; dev = seeds 1-3, harness iteration only):
//! verdict sets 28-30 and 31-33, run once. Win: L5's pooled success rate beats greedy's on both verdict sets,
//! AND the McNemar exact test pooled over both sets (L5-only successes > greedy-only successes) gives p < 0.05.

use crate::l1::{self, NP};
use crate::l3b::Kinds;
use crate::l3c::{self, M};
use crate::l4::Ctx;
use crate::l5::{self, Arena, Goal, Mind, Out};
use crate::pixel::{G, PX, Pos, Room, SubWorld, Truth, World, inside, overlap};
use std::collections::VecDeque;
use crate::stats;
use keyframe::model::Rng;

const WORLDS: u64 = 200; // goal worlds per seed (same as l5)
const DIST: (usize, usize) = (2, 5); // target distance from the block, cells
const ARMS: [&str; 4] = ["random", "greedy (no model)", "L5 plan (learned model)", "oracle (ground truth)"];
const CAUSES: [&str; 8] = [
    "no plan at start: no track on the object",
    "no plan at start: kind not learned pushable",
    "no plan at start: other (occupancy / self estimate)",
    "self-estimate error",
    "distractor interference",
    "object-estimate error (no distractor)",
    "plan found, prediction failed",
    "ran out of steps (no failed prediction)",
];

/// A goal from ground truth only: a true block and an oracle-reachable target cell 2-5 away. No arm, no learner.
pub(crate) fn fair_goal(w: &World, gr: &mut Rng) -> Option<(usize, Pos)> {
    let cands: Vec<(usize, Vec<Pos>)> = (0..w.blocks.len())
        .map(|bi| {
            let b = w.blocks[bi];
            let tg = (1..G - 1).flat_map(|y| (1..G - 1).map(move |x| (x, y))).filter(|&c| (DIST.0..=DIST.1).contains(&(c.0.abs_diff(b.0) + c.1.abs_diff(b.1))) && l5::oracle(w, bi, c).is_some()).collect();
            (bi, tg)
        })
        .filter(|x: &(usize, Vec<Pos>)| !x.1.is_empty())
        .collect();
    if cands.is_empty() {
        return None;
    }
    let (bi, tg) = &cands[gr.below(cands.len())];
    Some((*bi, tg[gr.below(tg.len())]))
}

const SUB_TRIES: usize = 20; // subpixel goal sampling: candidates drawn before a world is skipped

/// Subpixel goal from ground truth only: a true block and a target patch 2-5 patches (Manhattan) from its home
/// patch. Success = the block's home patch (the patch holding most of it, i.e. its center within that 4x4 patch)
/// is the target. Drawn uniformly (block, then target), kept only if `oracle_sub` solves it within the budget on
/// a replay of this world (the oracle arm then repeats that exact run), else redrawn without it.
pub(crate) fn fair_goal_sub(t: &Truth, gr: &mut Rng, ws: u64, acts: &[usize]) -> Option<(usize, Pos)> {
    let mut cands: Vec<(usize, Vec<Pos>)> = (0..t.blocks.len())
        .map(|bi| {
            let b = Truth::home(t.blocks[bi]);
            (bi, (1..G - 1).flat_map(|y| (1..G - 1).map(move |x| (x, y))).filter(|&c| (DIST.0..=DIST.1).contains(&(c.0.abs_diff(b.0) + c.1.abs_diff(b.1)))).collect())
        })
        .collect();
    for _ in 0..SUB_TRIES {
        cands.retain(|x| !x.1.is_empty());
        if cands.is_empty() {
            return None;
        }
        let i = gr.below(cands.len());
        let j = gr.below(cands[i].1.len());
        let (bi, c) = (cands[i].0, cands[i].1.swap_remove(j));
        let mut w: SubWorld = l5::replay(ws, acts);
        for _ in 0..l5::SUB_GOAL_STEPS {
            let Some(a) = oracle_sub(&w.t, bi, c) else { break };
            w.step(a);
            if Truth::home(w.t.blocks[bi]) == c {
                return Some((bi, c));
            }
        }
    }
    None
}

/// Subpixel oracle on ground truth (pixels): push the block along one axis until its home patch matches the
/// goal there, then along the other (x first unless that L-path is blocked; the block's 1-px sweep must stay
/// clear of items and other blocks). Pushes from a zone behind the block (0-2 px gap, <= 1 px off its line);
/// gets there by BFS over 1-px body moves in which no 1-3 px overshoot touches the block, items or other blocks.
/// A push never overshoots: the home window is 4 px wide and a step moves at most 3. None = no way found.
pub(crate) fn oracle_sub(t: &Truth, bi: usize, goal: Pos) -> Option<usize> {
    let o = t.blocks[bi];
    let h = Truth::home(o);
    if h == goal {
        return None;
    }
    let others = |p: Pos| t.items.iter().any(|&i| overlap(i, p)) || t.blocks.iter().enumerate().any(|(j, &b)| j != bi && overlap(b, p));
    let hv = |p: Pos, ax: usize| if ax == 0 { Truth::home(p).0 } else { Truth::home(p).1 };
    let gv = [goal.0, goal.1];
    let sweep = |mut p: Pos, ax: usize| -> Option<Pos> {
        while hv(p, ax) != gv[ax] {
            let up = hv(p, ax) < gv[ax];
            let v = if ax == 0 { &mut p.0 } else { &mut p.1 };
            *v = if up { *v + 1 } else { *v - 1 };
            if inside(p).is_none() || others(p) {
                return None;
            }
        }
        Some(p)
    };
    let ax = if h.0 == goal.0 { 1 } else if h.1 == goal.1 || sweep(o, 0).and_then(|p| sweep(p, 1)).is_some() { 0 } else { 1 };
    sweep(o, ax).and_then(|p| sweep(p, 1 - ax))?;
    let a = if ax == 0 { if goal.0 > h.0 { 3 } else { 2 } } else if goal.1 > h.1 { 1 } else { 0 };
    let dirs: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    let d = dirs[a];
    let zone = |b: Pos| {
        let (ex, ey) = (o.0 as isize - b.0 as isize, o.1 as isize - b.1 as isize);
        let (along, perp) = if ax == 0 { (ex * d.0, ey) } else { (ey * d.1, ex) };
        (4..=6).contains(&along) && perp.abs() <= 1
    };
    if zone(t.body) {
        return Some(a);
    }
    let id = |p: Pos| p.1 * PX + p.0;
    let (mut first, mut seen) = (vec![None::<usize>; PX * PX], vec![false; PX * PX]);
    seen[id(t.body)] = true;
    let mut q = VecDeque::from([t.body]);
    while let Some(p) = q.pop_front() {
        for (b, dd) in dirs.into_iter().enumerate() {
            let mv = |k: isize| inside(((p.0 as isize + k * dd.0) as usize, (p.1 as isize + k * dd.1) as usize));
            let Some(p1) = mv(1) else { continue };
            if seen[id(p1)] {
                continue;
            }
            let safe = (1..=3).all(|k| mv(k).is_none_or(|pk| !overlap(pk, o) && !others(pk)));
            if !(safe || (b == a && zone(p1))) {
                continue;
            }
            seen[id(p1)] = true;
            first[id(p1)] = Some(first[id(p)].unwrap_or(b));
            if zone(p1) {
                return first[id(p1)];
            }
            q.push_back(p1);
        }
    }
    None
}

/// Every arm in `order` on one goal, each from a fresh clone of `base` and a replayed world. Indexed by arm.
pub(crate) fn run_arms<const N: usize, W: Arena>(ws: u64, acts: &[usize], base: &Mind, g: &Goal, order: &[usize], arm_seed: u64) -> [Out; N] {
    let mut out: [Out; N] = std::array::from_fn(|_| Out::default());
    for &arm in order {
        let mut w: W = l5::replay(ws, acts);
        let mut mind = base.clone();
        out[arm] = l5::run_arm(arm, &mut w, &mut mind, g, &mut Rng::new(arm_seed));
    }
    out
}

pub(crate) fn goal_of<W: Room>(bi: usize, (x, y): Pos, w: &W) -> Goal {
    let b = Truth::home(w.truth().blocks[bi]);
    Goal { track: None, kind: None, obj: b.1 * NP + b.0, goal: y * NP + x, id: bi as i8 + 1 }
}

/// McNemar exact test (two-sided binomial on the discordant pairs b, c).
pub(crate) fn mcnemar(b: usize, c: usize) -> f64 {
    let n = b + c;
    let lt: Vec<f64> = (0..=b.min(c)).scan(-(n as f64) * std::f64::consts::LN_2, |lp, k| {
        let v = *lp;
        *lp += ((n - k) as f64 / (k + 1) as f64).ln();
        Some(v)
    }).collect();
    let mx = lt.iter().cloned().fold(f64::MIN, f64::max);
    (2.0 * (mx + lt.iter().map(|l| (l - mx).exp()).sum::<f64>().ln()).exp()).min(1.0)
}

/// The L5 failure bucket (index into CAUSES): no plan at start, else the first failed prediction / no-plan /
/// believed-done event, attributed in priority order self > distractor > object estimate > model; none at all
/// means the plan ran as predicted but out of steps.
pub(crate) fn cause(o: &Out) -> usize {
    match (o.start, o.ev) {
        (s @ 1..=3, _) => s as usize - 1,
        (_, None) => 7,
        (_, Some([s, _, _, _])) if s => 3,
        (_, Some([_, d, n, _])) if d || n => 4,
        (_, Some([_, _, _, ob])) if ob => 5,
        _ => 6,
    }
}

/// One seed's life and goals; every arm in `order` (indices < N) on each goal.
pub(crate) fn seed_run<const N: usize, W: Arena>(seed: u64, order: &[usize]) -> (Vec<[Out; N]>, usize) {
    let (mut cont, _) = l1::train(seed, l5::mode::<W>());
    let mut r = Rng::new(seed ^ 0x0013_A3F0); // same action RNG and worlds as L3c / L4 / L5
    let (mut km, mut m, mut cx) = (Kinds::default(), M::default(), Ctx { contextual: true, ..Default::default() });
    for ep in 0..25u64 {
        l3c::episode_in(&mut W::make(2_000_000 + seed * 1000 + ep), 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
    }
    let mut gr = Rng::new(seed ^ 0x00FA_15A1); // goal sampling (ground truth only)
    let mut res = Vec::new();
    for ep in 0..WORLDS {
        let ws = 3_000_000 + seed * 1000 + ep;
        let mut w = W::make(ws);
        let cont0 = order.contains(&5).then(|| cont.clone()); // arm 5 relearns this episode's self look by replay
        let (mut tr, trace, prev, acts) = l3c::episode_in(&mut w, 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
        let Some((bi, c)) = w.fair_goal(&mut gr, ws, &acts) else { continue };
        let g = goal_of(bi, c, &w);
        tr.aim = None;
        assert_eq!(l5::replay::<W>(ws, &acts).truth(), w.truth(), "replay rebuilds the world");
        let look = cont0.map(|c0| {
            let (look, tr2) = crate::percept::look_from_replay::<W>(ws, &acts, c0);
            assert_eq!(tr2, trace, "replay reproduces the learner's trace");
            look
        });
        let base = Mind { prev, trace, tr, cont: cont.clone(), km: km.clone(), cx: cx.clone(), look: look.unwrap_or_default() };
        res.push(run_arms::<N, W>(ws, &acts, &base, &g, order, seed * 7_777 + ep * 31 + 5));
    }
    (res, WORLDS as usize)
}

pub(crate) fn pct(a: usize, b: usize) -> f32 {
    100.0 * a as f32 / b.max(1) as f32
}

/// Prints one set's tables; returns (per-arm successes, goals, McNemar b, c).
fn table(seeds: &[u64], rs: &[(Vec<[Out; 4]>, usize)]) -> ([usize; 4], usize, usize, usize) {
    let all: Vec<&[Out; 4]> = rs.iter().flat_map(|r| r.0.iter()).collect();
    let n = all.len();
    println!("\nseeds {seeds:?}: {n} goals in {} worlds (true block, oracle-reachable target 2-5 cells away)", rs.iter().map(|r| r.1).sum::<usize>());
    println!("| arm | success (pooled) | success per seed, mean [min,max] | steps to success | self-loc |\n|---|---|---|---|---|");
    let mut succ = [0; 4];
    for (i, name) in ARMS.iter().enumerate() {
        let (s, st, h, f) = all.iter().fold((0, 0, 0, 0), |a, o| (a.0 + o[i].success, a.1 + o[i].steps, a.2 + o[i].hits, a.3 + o[i].frames));
        succ[i] = s;
        let per = stats(&rs.iter().map(|r| pct(r.0.iter().map(|o| o[i].success).sum(), r.0.len())).collect::<Vec<_>>());
        println!("| {name} | {s}/{n} = {:.1}% | {per} | {:.1} | {:.1}% |", pct(s, n), st as f32 / s.max(1) as f32, pct(h, f));
    }
    let b = all.iter().filter(|o| o[2].success == 1 && o[1].success == 0).count();
    let c = all.iter().filter(|o| o[2].success == 0 && o[1].success == 1).count();
    let both: Vec<_> = all.iter().filter(|o| o[2].success == 1 && o[1].success == 1).collect();
    let ms = |i: usize| both.iter().map(|o| o[i].steps).sum::<usize>() as f32 / both.len().max(1) as f32;
    println!("McNemar L5 vs greedy: b (L5 only) = {b}, c (greedy only) = {c}, exact p = {:.4}; both succeed on {} goals, mean steps L5 {:.1} vs greedy {:.1}", mcnemar(b, c), both.len(), ms(2), ms(1));
    let (pp, pw, sp) = all.iter().fold((0, 0, 0), |a, o| (a.0 + o[2].pushes_pred, a.1 + o[2].pushes_wrong, a.2 + o[2].surprises));
    println!("L5: predicted pushes {pp}, wrong {:.1}%, surprises (replans) / goal {:.2}; oracle fails {} goals within the budget", pct(pw, pp), sp as f32 / n.max(1) as f32, n - succ[3]);
    let by = |st: u8| {
        let g: Vec<_> = all.iter().filter(|o| o[2].start == st).collect();
        let (s, p, w) = g.iter().fold((0, 0, 0), |a, o| (a.0 + o[2].success, a.1 + o[2].pushes_pred, a.2 + o[2].pushes_wrong));
        format!("{} goals, L5 success {s}, greedy success {}, L5 wrong pushes {w}/{p}", g.len(), g.iter().map(|o| o[1].success).sum::<usize>())
    };
    println!("L5 by state at goal time: first plan found: {}; no track: {}; kind not pushable: {}; no plan, other: {}", by(0), by(1), by(2), by(3));
    let fails: Vec<_> = all.iter().filter(|o| o[2].success == 0).collect();
    println!("| L5 failure cause (first thing that went wrong) | goals | share of L5 failures | of which greedy succeeded |\n|---|---|---|---|");
    for (k, name) in CAUSES.iter().enumerate() {
        let f: Vec<_> = fails.iter().filter(|o| cause(&o[2]) == k).collect();
        println!("| {name} | {} | {:.1}% | {} |", f.len(), pct(f.len(), fails.len()), f.iter().filter(|o| o[1].success == 1).count());
    }
    (succ, n, b, c)
}

/// `new`: the verdict sets 28-30 and 31-33, run once. Otherwise the dev set 1-3.
pub fn main(new: bool) {
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![28, 29, 30], vec![31, 32, 33]] } else { vec![vec![1, 2, 3]] };
    println!("L5 fair re-test, cells: ground-truth goals (move a true block to an oracle-reachable cell 2-5 away), {} steps per goal; every arm from one learner snapshot; L1 training, 25 L4 worlds, then {WORLDS} goal worlds per seed.", 60);
    let all: Vec<Vec<(Vec<[Out; 4]>, usize)>> = sets.iter().map(|s| std::thread::scope(|sc| s.iter().map(|&x| sc.spawn(move || seed_run::<4, World>(x, &[0, 1, 2, 3]))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect())).collect();
    let t: Vec<_> = sets.iter().zip(&all).map(|(s, rs)| table(s, rs)).collect();
    if new {
        // Pre-registered (module doc).
        let per_set = t.iter().all(|(s, n, _, _)| pct(s[2], *n) > pct(s[1], *n));
        let (b, c) = t.iter().fold((0, 0), |a, x| (a.0 + x.2, a.1 + x.3));
        let p = mcnemar(b, c);
        println!(
            "\nverdict: L5 vs greedy per set: {}; pooled McNemar b = {b}, c = {c}, p = {p:.4}; L5 WINS: {}",
            t.iter().map(|(s, n, _, _)| format!("{:.1}% vs {:.1}%", pct(s[2], *n), pct(s[1], *n))).collect::<Vec<_>>().join(", "),
            per_set && b > c && p < 0.05
        );
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l1::Contingency;
    use crate::l2::Tracker;

    /// A short scripted life: a few worlds, a few random steps each, then the goal and the arms (in `order`).
    fn life(order: &[usize]) -> Vec<((usize, Pos), [Out; 4])> {
        let (mut r, mut gr) = (Rng::new(9), Rng::new(10));
        let mut cont = Contingency::new(l1::NF);
        (0..2u64)
            .filter_map(|ep| {
                let ws = 77 + ep;
                let acts: Vec<usize> = (0..8).map(|_| r.below(5)).collect();
                let mut w = World::new(ws);
                let mut prev = w.frame();
                for &a in &acts {
                    w.step(a);
                    prev = w.frame();
                }
                let goal = fair_goal(&w, &mut gr)?;
                let base = Mind { prev, trace: vec![0.0; NP * NP], tr: Tracker::new(), cont: cont.clone(), km: Kinds::default(), cx: Ctx { contextual: true, ..Default::default() }, look: Default::default() };
                let out = run_arms::<4, World>(ws, &acts, &base, &goal_of(goal.0, goal.1, &w), order, ep);
                cont.learn(acts[0], &vec![l1::STILL; NP * NP]); // the learner moves on between goals, arm-independently
                Some((goal, out))
            })
            .collect()
    }

    #[test]
    fn goal_sampling_is_arm_independent() {
        let (a, b) = (life(&[0, 1, 2, 3]), life(&[3, 1, 0, 2]));
        assert!(!a.is_empty());
        assert_eq!(a.iter().map(|x| x.0).collect::<Vec<_>>(), b.iter().map(|x| x.0).collect::<Vec<_>>());
        // and every goal is a true block with an oracle-reachable target 2-5 cells away
        let mut gr = Rng::new(3);
        let w = World::new(5);
        let (bi, c) = fair_goal(&w, &mut gr).unwrap();
        let d = c.0.abs_diff(w.blocks[bi].0) + c.1.abs_diff(w.blocks[bi].1);
        assert!((2..=5).contains(&d) && l5::oracle(&w, bi, c).is_some());
    }

    #[test]
    fn learner_snapshot_is_restored_for_each_arm() {
        let fwd = life(&[0, 1, 2, 3]);
        let rev = life(&[3, 2, 1, 0]);
        let alone: Vec<[Out; 4]> = (0..4).map(|arm| life(&[arm])[0].1.clone()).collect();
        for arm in 0..4 {
            assert_eq!(fwd[0].1[arm], rev[0].1[arm], "arm {arm} depends on arm order");
            assert_eq!(fwd[0].1[arm], alone[arm][arm], "arm {arm} depends on other arms having run");
        }
        assert!(fwd[0].1.iter().any(|o| o.frames > 0), "the arms acted");
    }

    #[test]
    fn mcnemar_on_hand_made_tables() {
        // b = 10, c = 2: p = 2 * (C(12,0) + C(12,1) + C(12,2)) / 2^12 = 158 / 4096
        assert!((mcnemar(10, 2) - 158.0 / 4096.0).abs() < 1e-12);
        assert!((mcnemar(2, 10) - 158.0 / 4096.0).abs() < 1e-12, "two-sided, symmetric");
        assert!((mcnemar(0, 6) - 2.0 / 64.0).abs() < 1e-12);
        assert_eq!(mcnemar(5, 5), 1.0);
        assert_eq!(mcnemar(0, 0), 1.0);
        assert!(mcnemar(700, 600) > 0.0 && mcnemar(700, 600) < 0.01, "large n does not underflow");
    }
}
