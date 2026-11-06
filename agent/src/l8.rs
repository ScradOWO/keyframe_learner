//! L8: the momentum world. One new physical law: a pushed block slides on in the push direction until a wall, a static
//! item or another block stops it (`World::slide`), instead of moving one cell. Everything else is the cell world.
//!
//! The learner is not told. Two questions:
//!
//! A. Prediction. Does L4's contingency learner, unchanged ("it moves when pushed unless something is behind it", one
//!    patch), predict where a pushed block ends up, against a minimal extension that applies the same contingency
//!    again at every patch the object passes?
//!    - Observation (learner state only, `l4::Slide`): after a directed contact, if something (me) moved into the
//!      object's patch, the first patch along the push line that now looks like the object did (patch MSE under L1's
//!      MATCH_MSE, brightness-normalized) and did not before; else 0. (Dev: a flow-based "something arrived" was
//!      first tried; distractors and walk-through ghosts made it noisy.)
//!    - Extension (`l4::Ctx::roll`): counts of "went on one more patch" vs "stopped", past the first patch, by
//!      whether the next patch is free or occupied in L4's occupancy estimate, split into untracked still things and
//!      tracks. In the cell world it learns "stops after one" (P(go on) ~ 0), which is L4's prediction; nothing about
//!      sliding is coded.
//!    - Predictors, both from even episodes, scored on odd ones (held out), on contacts whose thing is truly a block:
//!      L4 = L4's own key (kind bucket, first patch occupied) on L4's moved / not moved, displacement 1 or 0.
//!      L8 = the same key on "it went somewhere" for the first patch, then go on while P(go on | next patch) > 0.5.
//!      Scored: predicted displacement == true displacement (cells), on all held-out block contacts, and given that
//!      the block truly moved (first-patch decision taken as "moves", so only "where it ends up" is scored).
//!
//! B. Planning. The l5fair / l5c protocol (arm-independent ground-truth goals from `fair_goal` with a sliding oracle,
//!    one learner snapshot per arm, 60 steps, paired McNemar exact) in the momentum world. Arms: random, greedy (no
//!    model), oracle (ground truth), L5c (the unchanged L4 model, `l5::run_arm` arm 4), L8 (arm 7) = L5c whose
//!    planner also uses the learned P(go on) (`l5::Model::roll`, still-thing or track rates), and which, after a
//!    planned push, takes the object to be at the predicted stop if that patch is salient (the tracker cannot follow
//!    a jump of more than one patch).
//!    Momentum-world-only settings, fixed on dev 1-3 and applied to L5c and L8 alike: (1) the optimistic push rule is
//!    mean + 2 sd (`l5c::Unknown::bold`; with + 1 sd both arms found "not pushable" on 84% of dev goals, because the
//!    pooled prior is lower when blocks end up stuck on walls); (2) the planner's occupancy is L6b's (target free,
//!    only perception-v2-filled patches inside the ring occupied; with L4's, salient floor and distractors stopped
//!    predicted slides early). Dev with both: L5c 80.8%, L8 84.0%, greedy 77.3%.
//!
//! Pre-registered (written before the verdict seeds were run; dev = seeds 1-3, iteration allowed there only):
//! verdict sets 67-69 and 70-72, run once.
//! - A wins if, on both verdict sets, L8's held-out accuracy given that the block moved, in the momentum world, beats
//!   L4's, and in the cell world L8's accuracy on all held-out block contacts is within 2 points of L4's (the extension
//!   costs nothing where blocks do not slide).
//! - B wins if, on both verdict sets, L8's pooled success beats both L5c's and greedy's, AND the McNemar exact tests
//!   pooled over both sets (L8 vs L5c, L8 vs greedy) each have L8-only > other-only with p < 0.05.

use crate::l1::{self, Mode};
use crate::l3b::Kinds;
use crate::l3c::{self, M};
use crate::l4::{Ctx, Slide};
use crate::l5::{self, Arena, Out, rate};
use crate::l5fair::{mcnemar, pct, seed_run};
use crate::pixel::{Pos, Room, Truth, World};
use crate::stats;
use keyframe::model::Rng;
use std::collections::HashMap;

/// The cell world with sliding blocks.
pub struct Mom(pub World);

impl Room for Mom {
    fn step(&mut self, a: usize) -> Option<usize> {
        self.0.step(a)
    }
    fn frame(&mut self) -> Vec<f32> {
        self.0.frame()
    }
    fn truth(&self) -> Truth {
        self.0.truth()
    }
}

impl Arena for Mom {
    const SUB: bool = false;
    const SLIDE: bool = true;
    fn make(seed: u64) -> Self {
        let mut w = World::new(seed);
        w.slide = true;
        Mom(w)
    }
    fn oracle(&self, bi: usize, goal: Pos) -> Option<usize> {
        l5::oracle(&self.0, bi, goal)
    }
    fn fair_goal(&self, gr: &mut Rng, _: u64, _: &[usize]) -> Option<(usize, Pos)> {
        crate::l5fair::fair_goal(&self.0, gr)
    }
}

/// The L4 life `l5fair::seed_run` starts with (L1 training, 25 L4 worlds), on its own: the contacts it saw.
fn life<W: Arena>(seed: u64) -> Vec<Slide> {
    let (mut cont, _) = l1::train(seed, Mode::Cells);
    let mut r = Rng::new(seed ^ 0x0013_A3F0);
    let (mut km, mut m, mut cx) = (Kinds::default(), M::default(), Ctx { contextual: true, ..Default::default() });
    for ep in 0..25u64 {
        l3c::episode_in(&mut W::make(2_000_000 + seed * 1000 + ep), 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
    }
    cx.slides
}

/// Held-out displacement accuracy on true-block contacts, (n, correct): [all contacts; contacts that truly moved it,
/// predicted given that it moves (the first-patch decision taken as "moves"); those that truly moved it >= 2 cells, same].
/// Counts from even episodes, scoring odd ones. `extended`: L8, else L4 (see module doc).
pub fn accuracy(sl: &[Slide], extended: bool) -> [(usize, usize); 3] {
    let (mut start, roll) = (HashMap::<(usize, usize), (usize, usize)>::new(), roll_of(&sl.iter().filter(|s| s.ep % 2 == 0).cloned().collect::<Vec<_>>()));
    for s in sl.iter().filter(|s| s.ep % 2 == 0) {
        let v = start.entry((s.bucket, s.occ(1))).or_default();
        (v.0, v.1) = (v.0 + 1, v.1 + if extended { s.seen >= 1 } else { s.moved } as usize);
    }
    let go_on = |s: &Slide, mut d: usize| {
        while extended && d >= 1 && d < s.line.len() && rate(roll[(s.bucket > 0) as usize][s.occ(d + 1)]) > 0.5 {
            d += 1;
        }
        d
    };
    let mut out = [(0, 0); 3];
    for s in sl.iter().filter(|s| s.ep % 2 == 1) {
        let Some(t) = s.truth else { continue };
        let d = go_on(s, (rate(start.get(&(s.bucket, s.occ(1))).copied().unwrap_or_default()) > 0.5) as usize);
        let dm = go_on(s, 1);
        for (i, o) in out.iter_mut().enumerate() {
            let (keep, ok) = [(true, d == t), (t >= 1, dm == t), (t >= 2, dm == t)][i];
            if keep {
                (o.0, o.1) = (o.0 + 1, o.1 + ok as usize);
            }
        }
    }
    out
}

/// Learned (passes, went on) counts [untracked still thing / track][next patch free / occupied], as `Ctx::roll` counts them.
fn roll_of(sl: &[Slide]) -> [[(usize, usize); 2]; 2] {
    let mut roll = [[(0, 0); 2]; 2];
    for s in sl {
        for j in 1..=s.seen {
            let d = &mut roll[(s.bucket > 0) as usize][s.occ(j + 1)];
            (d.0, d.1) = (d.0 + 1, d.1 + (j < s.seen) as usize);
        }
    }
    roll
}

const ORDER: [usize; 5] = [0, 1, 3, 4, 7];
const NAMES: [(usize, &str); 5] = [(0, "random"), (1, "greedy (no model)"), (4, "L5c (L4 model, unchanged)"), (7, "L8 (L5c + learned sliding)"), (3, "oracle (ground truth)")];

struct SeedR {
    pred: [Vec<Slide>; 2], // cell world, momentum world
    goals: (Vec<[Out; 8]>, usize),
}

fn acc_str(a: (usize, usize)) -> String {
    format!("{}/{} = {:.1}%", a.1, a.0, pct(a.1, a.0))
}

/// Prints one set's tables; returns ([L4, L8] momentum accuracy, [L4, L8] cell accuracy, successes per arm, goals, b/c vs L5c, b/c vs greedy).
#[allow(clippy::type_complexity)]
fn table(seeds: &[u64], rs: &[SeedR]) -> ([f32; 2], [f32; 2], [usize; 8], usize, (usize, usize), (usize, usize)) {
    println!("\nseeds {seeds:?}\n| world | learner | held-out true-block contacts: displacement correct | given it moved | given it moved >= 2 cells | learned P(go on), next free / occupied (passes): still things; tracks |\n|---|---|---|---|---|---|");
    let (mut mom, mut cell) = ([0f32; 2], [0f32; 2]);
    for (w, name) in ["cells", "momentum"].iter().enumerate() {
        let all: Vec<Slide> = rs.iter().flat_map(|r| r.pred[w].iter().cloned()).collect();
        let ro = roll_of(&all);
        for (e, lname) in ["L4 (unchanged)", "L8 (+ go on)"].iter().enumerate() {
            // held-out halves are within each seed's own life
            let (n, k) = rs.iter().map(|r| accuracy(&r.pred[w], e == 1)[0]).fold((0, 0), |x, y| (x.0 + y.0, x.1 + y.1));
            let sum = |i: usize| rs.iter().map(|r| accuracy(&r.pred[w], e == 1)[i]).fold((0, 0), |x, y| (x.0 + y.0, x.1 + y.1));
            let (a1, a2) = (sum(1), sum(2));
            let ro_s = if e == 1 { ro.iter().map(|r| format!("{:.2} ({}) / {:.2} ({})", rate(r[0]), r[0].0, rate(r[1]), r[1].0)).collect::<Vec<_>>().join("; ") } else { "n/a".into() };
            println!("| {name} | {lname} | {} | {} | {} | {ro_s} |", acc_str((n, k)), acc_str(a1), acc_str(a2));
            if w == 1 { mom[e] = pct(a1.1, a1.0) } else { cell[e] = pct(k, n) }
        }
    }
    let all: Vec<&[Out; 8]> = rs.iter().flat_map(|r| r.goals.0.iter()).collect();
    let n = all.len();
    println!("\nmomentum world: {n} goals in {} worlds (true block, target 2-5 cells away that the sliding oracle reaches), 60 steps\n| arm | success (pooled) | per seed, mean [min,max] | steps to success | self-loc |\n|---|---|---|---|---|", rs.iter().map(|r| r.goals.1).sum::<usize>());
    let mut succ = [0; 8];
    for &(i, name) in &NAMES {
        let (s, st, h, f) = all.iter().fold((0, 0, 0, 0), |a, o| (a.0 + o[i].success, a.1 + o[i].steps, a.2 + o[i].hits, a.3 + o[i].frames));
        succ[i] = s;
        let per = stats(&rs.iter().map(|r| pct(r.goals.0.iter().map(|o| o[i].success).sum(), r.goals.0.len())).collect::<Vec<_>>());
        println!("| {name} | {s}/{n} = {:.1}% | {per} | {:.1} | {:.1}% |", pct(s, n), st as f32 / s.max(1) as f32, pct(h, f));
    }
    let disc = |x: usize, y: usize| (all.iter().filter(|o| o[x].success == 1 && o[y].success == 0).count(), all.iter().filter(|o| o[x].success == 0 && o[y].success == 1).count());
    let (v4, vg, cg) = (disc(7, 4), disc(7, 1), disc(4, 1));
    println!("McNemar L8 vs L5c: b = {}, c = {}, p = {:.4}; L8 vs greedy: b = {}, c = {}, p = {:.4}; L5c vs greedy: b = {}, c = {}, p = {:.4}", v4.0, v4.1, mcnemar(v4.0, v4.1), vg.0, vg.1, mcnemar(vg.0, vg.1), cg.0, cg.1, mcnemar(cg.0, cg.1));
    for &(i, name) in &NAMES[2..4] {
        let (pp, pw, sp) = all.iter().fold((0, 0, 0), |a, o| (a.0 + o[i].pushes_pred, a.1 + o[i].pushes_wrong, a.2 + o[i].surprises));
        let st = |k: u8| all.iter().filter(|o| o[i].start == k).count();
        println!("{name}: predicted pushes {pp}, of which the goal block did not move {:.1}%, surprises (replans) / goal {:.2}; no plan at start: no object {}, not pushable {}, other {}", pct(pw, pp), sp as f32 / n.max(1) as f32, st(1), st(2), st(3));
    }
    let causes = ["no plan at start: no object", "no plan at start: not pushable", "no plan at start: other", "self-estimate error", "distractor interference", "object-estimate error", "plan found, prediction failed", "ran out of steps"];
    println!("| failure cause (first thing that went wrong) | L5c | L8 | of L8's, greedy succeeded |\n|---|---|---|---|");
    for (k, c) in causes.iter().enumerate() {
        let f = |i: usize| all.iter().filter(|o| o[i].success == 0 && crate::l5fair::cause(&o[i]) == k).count();
        println!("| {c} | {} | {} | {} |", f(4), f(7), all.iter().filter(|o| o[7].success == 0 && o[1].success == 1 && crate::l5fair::cause(&o[7]) == k).count());
    }
    (mom, cell, succ, n, v4, vg)
}

/// `new`: the verdict sets 67-69 and 70-72, run once. Otherwise the dev set 1-3.
pub fn main(new: bool) {
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![67, 68, 69], vec![70, 71, 72]] } else { vec![vec![1, 2, 3]] };
    println!("L8, momentum world (a pushed block slides until stopped). A: held-out displacement prediction after the 25-world L4 life (cells vs momentum). B: l5fair/l5c goal protocol in the momentum world.");
    let all: Vec<Vec<SeedR>> = sets
        .iter()
        .map(|s| std::thread::scope(|sc| s.iter().map(|&x| sc.spawn(move || SeedR { pred: [life::<World>(x), life::<Mom>(x)], goals: seed_run::<8, Mom>(x, &ORDER) })).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect()))
        .collect();
    let t: Vec<_> = sets.iter().zip(&all).map(|(s, rs)| table(s, rs)).collect();
    if new {
        // Pre-registered (module doc).
        let a = t.iter().all(|x| x.0[1] > x.0[0] && (x.1[1] - x.1[0]).abs() <= 2.0);
        let per = t.iter().all(|x| x.2[7] > x.2[4] && x.2[7] > x.2[1]);
        let (b4, c4, bg, cg) = t.iter().fold((0, 0, 0, 0), |a, x| (a.0 + x.4.0, a.1 + x.4.1, a.2 + x.5.0, a.3 + x.5.1));
        let (p4, pg) = (mcnemar(b4, c4), mcnemar(bg, cg));
        println!("\nverdict A: momentum accuracy L8 vs L4 per set: {}; cells L8 - L4 per set: {}; A WINS: {a}", t.iter().map(|x| format!("{:.1}% vs {:.1}%", x.0[1], x.0[0])).collect::<Vec<_>>().join(", "), t.iter().map(|x| format!("{:+.1}", x.1[1] - x.1[0])).collect::<Vec<_>>().join(", "));
        println!(
            "verdict B: per set L8 / L5c / greedy: {}; pooled McNemar L8 vs L5c b = {b4}, c = {c4}, p = {p4:.4}; L8 vs greedy b = {bg}, c = {cg}, p = {pg:.4}; B WINS: {}",
            t.iter().map(|x| format!("{:.1}% / {:.1}% / {:.1}%", pct(x.2[7], x.3), pct(x.2[4], x.3), pct(x.2[1], x.3))).collect::<Vec<_>>().join(", "),
            per && b4 > c4 && p4 < 0.05 && bg > cg && pg < 0.05
        );
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l1::NP;
    use crate::l5::{Model, plan};

    /// A contact on a line of `n` patches, the first `k` free (then occupied), outcome `seen` (and the truth).
    fn sl(ep: usize, n: usize, k: usize, seen: usize) -> Slide {
        Slide { ep, bucket: 2, line: (0..n).map(|j| j >= k).collect(), moved: seen == 1, seen, truth: Some(seen) }
    }

    #[test]
    fn go_on_rate_is_learned_from_outcomes_not_assumed() {
        // momentum: it stops right before the first occupied patch
        let mom: Vec<Slide> = (0..40).map(|i| { let k = 1 + i % 5; sl(i, 8, k, k) }).collect();
        assert_eq!(accuracy(&mom, true)[0], (20, 20), "L8 learns where it stops");
        let l4 = accuracy(&mom, false);
        assert!(l4[1] == (20, 4) && l4[2] == (16, 0), "L4 never predicts more than one patch: {l4:?}");
        // cells: it moves one patch whatever lies beyond; the extension learns that too, and matches L4
        let cells: Vec<Slide> = (0..40).map(|i| sl(i, 8, 1 + i % 5, 1)).collect();
        assert_eq!(accuracy(&cells, true), accuracy(&cells, false));
        assert_eq!(accuracy(&cells, true)[0], (20, 20));
        let r = roll_of(&cells);
        assert!(r[1][0].0 > 0 && r[1][0].1 == 0, "P(go on | free) learned ~0 in the cell world: {r:?}");
    }

    #[test]
    fn planner_slides_only_when_the_model_says_so() {
        let at = |x: usize, y: usize| y * NP + x;
        let mut occ = vec![false; NP * NP];
        occ[at(9, 5)] = true; // something at x = 9 stops it
        let mv = [Some((0, -1)), Some((0, 1)), Some((-1, 0)), Some((1, 0)), None];
        let one = plan(at(4, 5), at(5, 5), at(8, 5), &occ, &Model { mv, p: [0.9, 0.1], roll: [0.0; 2] }).unwrap();
        assert_eq!(one.iter().filter(|s| s.push).count(), 3, "one patch per push");
        let slide = plan(at(4, 5), at(5, 5), at(8, 5), &occ, &Model { mv, p: [0.9, 0.1], roll: [0.9, 0.1] }).unwrap();
        assert_eq!(slide.len(), 1);
        assert_eq!((slide[0].me, slide[0].obj), (at(5, 5), at(8, 5)), "one push, it stops before the occupied patch");
        assert!(plan(at(4, 5), at(5, 5), at(7, 5), &occ, &Model { mv, p: [0.9, 0.1], roll: [0.9, 0.1] }).is_none_or(|p| p.len() > 1), "it cannot stop mid-way on a free line");
    }

    #[test]
    fn sliding_oracle_and_goals() {
        let mut w = Mom::make(5);
        w.0.items.clear();
        w.0.distractors.clear();
        w.0.body = (3, 3);
        w.0.blocks = vec![(4, 3), (9, 9), (1, 9)];
        assert_eq!(w.oracle(0, (10, 3)), Some(3), "push right: it slides to the wall");
        w.step(3);
        assert_eq!(w.0.blocks[0], (10, 3));
        // a sampled goal is one the sliding oracle actually reaches in the momentum world
        let mut gr = Rng::new(1);
        let (bi, c) = w.fair_goal(&mut gr, 0, &[]).unwrap();
        let reached = (0..60).any(|_| match w.oracle(bi, c) {
            Some(a) => { w.step(a); w.0.blocks[bi] == c }
            None => false,
        });
        assert!(reached, "goal {c:?} for block {bi}");
    }
}
