//! Curious agent, experiment 1: does compression-progress curiosity explore better than random,
//! count-based or raw-surprise exploration, and does it avoid the noisy-TV trap?
//!
//! World model: one keyframe `Model` over [view_t, view_{t+1}] labeled by the action; `learn` returns
//! the transition's surprise in bits. Policy: the same tabular Q-learner over (cell, action) for
//! every intrinsic reward. `cargo run --release [-- centered]` prints the results table.
//! `cargo run --release -- l1 [fresh]` runs the L0 pixel world / L1 self-discovery experiment instead (src/l1.rs).
//! `l1 subpixel [coarse]` runs L1b on the 1-px-position world; `l2 [fresh] [subpixel]` runs L2 (src/l2.rs) with the L2b tracker;
//! `l3 [fresh] [subpixel]` runs L3, curious vs random interaction (src/l3.rs);
//! `l3 directed` is the post-hoc contact definition; `l3b [fresh|fresh7] [subpixel]` runs L3b, kind-level curiosity (src/l3b.rs);
//! `l3c [dev|new]` runs L3c, kind curiosity with persistent targets and detours (src/l3c.rs; dev = seeds 1-3, new = 10-15).
//! `l4 [dev|new]` runs L4, the contextual push-outcome model (src/l4.rs; dev = seeds 1-3, new = 16-21).
//! `l5 [dev|new]` runs L5, self-set goals with planning on the learned model (src/l5.rs; dev = 1-3, new = 22-27).
//! `l5fair [dev|new]` re-tests L5 on arm-independent ground-truth goals, paired vs greedy (src/l5fair.rs; dev = 1-3, new = 28-33).
//! `percept [dev|new]` measures perception v2 (src/percept.rs; dev = 1-3, new = 46-48); `l5c subpixel v2 [new]` runs L5c vs L5c + v2 (new = 49-54).
//! `l5c [dev|new]` adds L5c, still blobs as unknown-kind objects with an optimistic push model (src/l5c.rs; dev = 1-3, new = 34-39).
//! `l6 [dev|new]` runs L6, words for things: a teacher speaks, the agent grounds words in its own kinds and follows spoken instructions (src/l6.rs; dev = 1-3, new = 55-60).
//! `l6b [dev|new]` runs L6b, try before committing on "box" instructions (src/l6b.rs; dev = 1-3, new = 61-66).
//! `l7 [dev|new]` runs L7, a real teacher's language: Claude Haiku's free English instead of four scripted words (src/l7.rs; dev = 1-3, new = 73-78).
//! `l7 v2 [dev|new]` runs L7b, the syllabus loop: revised Haiku "me" lessons vs the first ones, paired (new = 79-84).
//! `l8 [dev|new]` runs L8, the momentum world: learned sliding, prediction and planning (src/l8.rs; dev = 1-3, new = 67-72).

mod env;
mod l1;
mod l2;
mod l3;
mod l3b;
mod l3c;
mod l4;
mod l5;
mod l5fair;
mod l5c;
mod l6;
mod l6b;
mod l7;
mod l8;
mod diag3;
mod percept;
mod pixel;

use env::{Env, OBS, W};
use keyframe::model::{Config, Model, Rng, raw_bits};
use std::collections::VecDeque;

// Hyperparameters, fixed before any results were seen.
const STEPS: usize = 10_000;
const CHECKPOINTS: [usize; 4] = [500, 1_000, 2_500, 10_000];
const DEFAULT_SEEDS: [u64; 3] = [1, 2, 3];
const ALPHA: f32 = 0.2;
const GAMMA: f32 = 0.9;
const EPSILON: f32 = 0.1;
const SCALE_RATE: f32 = 0.01; // EMA rate of the running surprise scale
const LP_WINDOW: usize = 5; // learning progress: mean of older 5 minus mean of recent 5 surprises per cell
const SLEEP_EVERY: usize = 1_000;
const FRAME_CAP: usize = 300; // over this, sleep early (at most every SLEEP_MIN_GAP steps)
const SLEEP_MIN_GAP: usize = 100;
const HELD_OUT: usize = 500;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Reward {
    Random,
    Count,
    Surprise,
    Progress,
}

/// Per-cell learning progress over that cell's last 2*LP_WINDOW surprises. A new cell's history is
/// pre-filled with the no-model code length, i.e. "before any learning, everything is maximally surprising".
struct Progress {
    hist: Vec<VecDeque<f32>>,
    prior: f32,
}

impl Progress {
    fn new(prior: f32) -> Self {
        Progress { hist: vec![VecDeque::new(); W * W], prior }
    }
    /// Record a surprise at `cell`; returns older-window mean minus recent-window mean (positive = improving).
    fn push(&mut self, cell: usize, bits: f32) -> f32 {
        let h = &mut self.hist[cell];
        if h.is_empty() {
            h.extend(std::iter::repeat_n(self.prior, 2 * LP_WINDOW));
        }
        h.pop_front();
        h.push_back(bits);
        let mean = |it: std::collections::vec_deque::Iter<f32>| it.sum::<f32>() / LP_WINDOW as f32;
        mean(h.range(..LP_WINDOW)) - mean(h.range(LP_WINDOW..))
    }
}

struct RunResult {
    coverage: Vec<f32>, // at CHECKPOINTS
    tv_dwell: f32,
    tv_iframes: f32, // share of new keyframes (I-frames) spawned on steps in the TV region
    held_out_bits: f32,
    frames_final: usize,
    frames_max: usize,
    sleeps: usize,
}

fn concat(a: &[f32], b: &[f32]) -> Vec<f32> {
    [a, b].concat()
}

/// Fixed held-out transitions from a separate env + random walk (own seeds), never learned from.
fn held_out(seed: u64) -> Vec<(Vec<f32>, usize)> {
    let (mut e, mut r) = (Env::new(seed), Rng::new(seed ^ 0xABCD));
    let mut out = Vec::new();
    for t in 0..HELD_OUT * 4 {
        let a = r.below(4);
        let before = e.view();
        e.step(a);
        if t % 4 == 0 {
            out.push((concat(&before, &e.view()), a));
        }
    }
    out
}

/// `centered`: post-hoc variant (added after seeing the pre-registered results): reward minus its running
/// mean. With Q initialized to 0, an always-positive reward makes tried actions look better than untried ones.
fn run(kind: Reward, seed: u64, test: &[(Vec<f32>, usize)], centered: bool) -> RunResult {
    let reach = env::reachable();
    let n_reach = reach.iter().filter(|&&b| b).count() as f32;
    let mut e = Env::new(seed);
    let mut rng = Rng::new(seed.wrapping_mul(7919) + 17);
    let mut model = Model::new(Config::default(), 2 * OBS, seed);
    let mut q = vec![[0f32; 4]; W * W];
    let mut visits = vec![0u32; W * W];
    let mut lp = Progress::new(raw_bits(model.cfg.d, model.cfg.k));
    let (mut scale, mut r_mean) = (0f32, 0f32);
    let mut tv_spawns = 0usize;
    let (mut tv_steps, mut last_sleep, mut sleeps, mut frames_max) = (0usize, 0usize, 0usize, 0usize);
    let mut coverage = Vec::new();
    visits[env::idx(e.pos)] = 1;
    let mut view = e.view();
    for t in 1..=STEPS {
        let s = env::idx(e.pos);
        let greedy = kind != Reward::Random && rng.uniform() >= EPSILON;
        // Greedy with random tie-break, so untouched all-zero rows don't bias toward action 0.
        let a = if greedy {
            let best = q[s].iter().cloned().fold(f32::MIN, f32::max);
            let ties: Vec<usize> = (0..4).filter(|&a| q[s][a] == best).collect();
            ties[rng.below(ties.len())]
        } else {
            rng.below(4)
        };
        e.step(a);
        let s2 = env::idx(e.pos);
        let next = e.view();
        let spawned_before = model.iframes;
        let bits = model.learn(&concat(&view, &next), a);
        tv_spawns += (model.iframes > spawned_before && env::in_tv_region(e.pos)) as usize;
        scale = if t == 1 { bits } else { scale + SCALE_RATE * (bits - scale) };
        visits[s2] += 1;
        let progress = lp.push(s2, bits);
        let r = match kind {
            Reward::Random => 0.0,
            Reward::Count => 1.0 / (visits[s2] as f32).sqrt(),
            Reward::Surprise => bits / scale,
            Reward::Progress => progress / scale,
        };
        r_mean += SCALE_RATE * (r - r_mean);
        let r = if centered { r - r_mean } else { r };
        let target = r + GAMMA * q[s2].iter().cloned().fold(f32::MIN, f32::max);
        q[s][a] += ALPHA * (target - q[s][a]);
        view = next;
        tv_steps += env::in_tv_region(e.pos) as usize;

        frames_max = frames_max.max(model.keyframes());
        let over_cap = model.keyframes() > FRAME_CAP && t - last_sleep >= SLEEP_MIN_GAP;
        if t % SLEEP_EVERY == 0 || over_cap {
            model.sleep();
            last_sleep = t;
            sleeps += 1;
        }
        if CHECKPOINTS.contains(&t) {
            coverage.push(visits.iter().zip(&reach).filter(|&(&v, &ok)| ok && v > 0).count() as f32 / n_reach);
        }
    }
    let held_out_bits = test.iter().map(|(x, a)| model.surprise(x, *a)).sum::<f32>() / test.len() as f32;
    RunResult { coverage, tv_dwell: tv_steps as f32 / STEPS as f32, tv_iframes: tv_spawns as f32 / model.iframes as f32, held_out_bits, frames_final: model.keyframes(), frames_max, sleeps }
}

fn stats(v: &[f32]) -> String {
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    let (lo, hi) = (v.iter().cloned().fold(f32::MAX, f32::min), v.iter().cloned().fold(f32::MIN, f32::max));
    format!("{mean:.3} [{lo:.3},{hi:.3}]")
}

fn main() {
    let centered = std::env::args().any(|a| a == "centered");
    // `fresh`: seeds 4-6, never looked at while designing (confirmation run for post-hoc choices).
    let seeds: Vec<u64> = if std::env::args().any(|a| a == "fresh") { vec![4, 5, 6] } else { DEFAULT_SEEDS.to_vec() };
    let arg = |s: &str| std::env::args().any(|a| a == s);
    // `coarse`: post-hoc direction-only motion symbols (L1b), added only after seeing the pre-registered ones.
    let sub = [l1::Mode::Sub { vote: false, coarse: arg("coarse") }, l1::Mode::Sub { vote: true, coarse: arg("coarse") }];
    if arg("l1") {
        return l1::main(&seeds, if arg("subpixel") { &sub } else { &[l1::Mode::Cells] });
    }
    if arg("l7") {
        return l7::main(arg("new"), arg("v2"));
    }
    if arg("l8") {
        return l8::main(arg("new"));
    }
    if arg("l6b") {
        return l6b::main(arg("new"));
    }
    if arg("l6") {
        return l6::main(arg("new"));
    }
    if arg("l5c") {
        return l5c::main(arg("new"), arg("subpixel"), arg("v2"));
    }
    if arg("percept") {
        return percept::main(arg("new"));
    }
    if arg("l5fair") {
        return l5fair::main(arg("new"));
    }
    if arg("l5") {
        return l5::main(arg("new"));
    }
    if arg("l4") {
        return l4::main(arg("new"));
    }
    if arg("l3c") {
        return l3c::main(arg("new"));
    }
    if arg("diag3") {
        return diag3::main(&seeds);
    }
    if arg("l3b") {
        // `fresh7`: seeds 7-9, the L3b confirmation set (seeds 1-6 have been looked at).
        let seeds = if arg("fresh7") { vec![7, 8, 9] } else { seeds };
        return l3b::main(&seeds, if arg("subpixel") { sub[1] } else { l1::Mode::Cells });
    }
    if arg("l3") {
        return l3::main(&seeds, if arg("subpixel") { sub[1] } else { l1::Mode::Cells }, arg("directed"));
    }
    if arg("l2") {
        return l2::main(&seeds, if arg("subpixel") { sub[1] } else { l1::Mode::Cells });
    }
    let start = std::time::Instant::now();
    let test = held_out(1_000);
    let kinds = [Reward::Random, Reward::Count, Reward::Surprise, Reward::Progress];
    let jobs: Vec<(Reward, u64)> = kinds.iter().flat_map(|&k| seeds.iter().map(move |&s| (k, s))).collect();
    let results: Vec<RunResult> = std::thread::scope(|sc| {
        let hs: Vec<_> = jobs.iter().map(|&(k, s)| sc.spawn({ let test = &test; move || run(k, s, test, centered) })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let tv_cells = (0..W * W).filter(|&i| env::reachable()[i] && env::in_tv_region((i % W, i / W))).count();
    println!("{STEPS} steps, seeds {seeds:?}, mean [min,max], centered reward: {centered}. TV region = {tv_cells} of {} reachable cells.", env::reachable().iter().filter(|&&b| b).count());
    let mut header = String::from("| reward |");
    for c in CHECKPOINTS {
        header += &format!(" coverage@{c} |");
    }
    println!("{header} TV dwell | TV share of I-frames | held-out bits | keyframes end | keyframes max | sleeps |");
    println!("|{}", "---|".repeat(CHECKPOINTS.len() + 7));
    for (ki, k) in kinds.iter().enumerate() {
        let rs = &results[ki * seeds.len()..(ki + 1) * seeds.len()];
        let col = |f: &dyn Fn(&RunResult) -> f32| stats(&rs.iter().map(f).collect::<Vec<_>>());
        let mut row = format!("| {k:?} |");
        for c in 0..CHECKPOINTS.len() {
            row += &format!(" {} |", col(&|r| r.coverage[c]));
        }
        row += &format!(" {} | {} | {} |", col(&|r| r.tv_dwell), col(&|r| r.tv_iframes), col(&|r| r.held_out_bits));
        row += &format!(" {} | {} | {} |", col(&|r| r.frames_final as f32), col(&|r| r.frames_max as f32), col(&|r| r.sleeps as f32));
        println!("{row}");
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_reward_falls_as_a_cell_becomes_predictable() {
        // Same deterministic transition learned again and again: surprise drops, so progress is large
        // at first and then falls to about zero.
        let mut e = Env::new(3);
        e.pos = (3, 3);
        let before = e.view();
        e.step(3);
        let x = concat(&before, &e.view());
        let mut m = Model::new(Config::default(), 2 * OBS, 1);
        let mut lp = Progress::new(raw_bits(m.cfg.d, m.cfg.k));
        let rewards: Vec<f32> = (0..30).map(|_| lp.push(0, m.learn(&x, 3))).collect();
        // The first learn() has no keyframes yet and costs exactly the prior, so progress starts at 0.
        assert!(rewards[1..5].iter().all(|&r| r > 0.0), "early visits should be progress: {rewards:?}");
        let (early, late) = (rewards[..5].iter().sum::<f32>(), rewards[20..].iter().sum::<f32>());
        assert!(late < early, "progress should fall: {rewards:?}");
        assert!(late.abs() < 0.1 * early, "progress should vanish once predictable: {rewards:?}");
    }

    #[test]
    fn progress_is_negative_when_a_cell_gets_harder() {
        let mut lp = Progress::new(100.0);
        for _ in 0..10 {
            lp.push(5, 10.0);
        }
        assert!(lp.push(5, 50.0) < 0.0);
    }
}
