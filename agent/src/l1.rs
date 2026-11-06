//! L1: find which part of the image is "me" by contingency, in bits.
//!
//! Innate low-level vision (`flow`): per 4x4 patch, block matching of frame t+1 against frame t over
//! displacements in {-1,0,1}^2 patch units, after dividing each frame by its mean brightness. If even the
//! best match is poor, the patch is UNMATCHED (something appeared or disappeared there). Generic: it never
//! reads ground truth and knows nothing about bodies, blocks or actions.
//!
//! Learned (`Contingency`): location-invariant counts of (action, flow symbol) pooled over every patch,
//! Laplace-smoothed. Controllability of a patch = log2 p(flow | action) - log2 p(flow), scored before the
//! counts are updated (prequential). Plain counts, not `keyframe::model`: the variables are two small
//! discrete symbols, so a count table is the exact Bayes-optimal code and a keyframe memory adds nothing.
//!
//! Self estimate: argmax over patches of a controllability trace carried along the flow,
//! trace_t(p) = LAMBDA * trace_{t-1}(p - flow(p)) + pmi_t(p), reset at UNMATCHED patches.
//! LAMBDA was fixed before any evaluation was run. The raw per-frame argmax is reported too.

use crate::pixel::{ACTIONS, CELL, NOOP, PX, Pos, World};
use crate::stats;
use keyframe::model::Rng;

pub const P: usize = CELL; // patch side in pixels (patches happen to align with world cells; see report)
pub const NP: usize = PX / P; // patches per side
pub const NF: usize = 10; // 9 displacements + UNMATCHED
pub const STILL: u8 = 4; // displacement (0,0)
pub const UNMATCHED: u8 = 9;
const MATCH_MSE: f32 = 0.01; // best-match mean squared error above this = UNMATCHED

// Evaluation settings, fixed before any results were seen.
const EP_LEN: usize = 200;
const TRAIN_EPISODES: usize = 100; // N = 20,000 random-action learning steps per training seed
const TEST_EPISODES: usize = 10; // 2,000 test steps, fresh worlds, learning continues
const LAMBDA: f32 = 0.8;

/// Displacement (dx, dy) of flow symbol `f` (0..9).
pub fn disp(f: u8) -> (isize, isize) {
    (f as isize % 3 - 1, f as isize / 3 - 1)
}

fn normalized(f: &[f32]) -> Vec<f32> {
    let m = f.iter().sum::<f32>() / f.len() as f32 + 1e-6;
    f.iter().map(|v| v / m).collect()
}

/// Per patch of `next` (row-major NP x NP): which patch of `prev` it came from, as a flow symbol.
pub fn flow(prev: &[f32], next: &[f32]) -> Vec<u8> {
    let (a, b) = (normalized(prev), normalized(next));
    let mut out = vec![STILL; NP * NP];
    for py in 0..NP {
        for px in 0..NP {
            let mut best = (f32::MAX, STILL);
            // STILL first, so it wins exact ties.
            for f in std::iter::once(STILL).chain((0..9).filter(|&f| f != STILL)) {
                let (dx, dy) = disp(f);
                let (sx, sy) = (px as isize - dx, py as isize - dy);
                if sx < 0 || sy < 0 || sx >= NP as isize || sy >= NP as isize {
                    continue;
                }
                let mut sse = 0f32;
                for y in 0..P {
                    for x in 0..P {
                        let i = ((py * P + y) * PX + px * P + x) * 3;
                        let j = ((sy as usize * P + y) * PX + sx as usize * P + x) * 3;
                        sse += (0..3).map(|c| (b[i + c] - a[j + c]).powi(2)).sum::<f32>();
                    }
                }
                if sse < best.0 {
                    best = (sse, f);
                }
            }
            out[py * NP + px] = if best.0 / (P * P * 3) as f32 > MATCH_MSE { UNMATCHED } else { best.1 };
        }
    }
    out
}

/// Location-invariant counts of flow given action, pooled over all patches.
pub struct Contingency {
    c: [[f64; NF]; ACTIONS],
}

impl Contingency {
    pub fn new() -> Self {
        Contingency { c: [[0.0; NF]; ACTIONS] }
    }
    pub fn learn(&mut self, a: usize, flows: &[u8]) {
        flows.iter().for_each(|&f| self.c[a][f as usize] += 1.0);
    }
    /// log2 p(f | a) - log2 p(f), both Laplace-smoothed.
    pub fn pmi(&self, a: usize, f: u8) -> f32 {
        let f = f as usize;
        let na: f64 = self.c[a].iter().sum();
        let cf: f64 = self.c.iter().map(|r| r[f]).sum();
        let n: f64 = self.c.iter().flatten().sum();
        (((self.c[a][f] + 1.0) / (na + NF as f64)).log2() - ((cf + 1.0) / (n + NF as f64)).log2()) as f32
    }
}

/// Carry the trace along the flow, add this frame's controllability.
fn carry(trace: &[f32], flows: &[u8], pmi: &[f32]) -> Vec<f32> {
    (0..NP * NP)
        .map(|p| {
            let f = flows[p];
            let old = if f == UNMATCHED {
                0.0
            } else {
                let (dx, dy) = disp(f);
                trace[((p / NP) as isize - dy) as usize * NP + ((p % NP) as isize - dx) as usize]
            };
            LAMBDA * old + pmi[p]
        })
        .collect()
}

fn pid((x, y): Pos) -> usize {
    y * NP + x
}

fn near(p: usize, q: Pos) -> bool {
    (p % NP).abs_diff(q.0) <= 1 && (p / NP).abs_diff(q.1) <= 1
}

/// argmax with uniform random tie-break among (near-)equal maxima.
fn argmax(v: &[f32], r: &mut Rng) -> usize {
    let m = v.iter().cloned().fold(f32::MIN, f32::max);
    let ties: Vec<usize> = (0..v.len()).filter(|&i| v[i] >= m - 1e-6).collect();
    ties[r.below(ties.len())]
}

const METHODS: [&str; N_METHODS] = ["self: controllability trace (pre-registered)", "self: per-frame controllability, no trace", "baseline: random patch", "baseline: largest motion", "baseline: largest pixel change"];
const N_METHODS: usize = 5;
const CLASSES: [&str; 6] = ["body", "pushed block (push frames)", "distractor", "background", "static item", "cell the body just left"];

struct Acc {
    hits: [usize; N_METHODS],
    frames: usize,
    pmi: [(f64, usize); 6],
    trace: [(f64, usize); 6],
    pushes: usize,
}

fn add(acc: &mut [(f64, usize); 6], k: usize, v: f32) {
    acc[k].0 += v as f64;
    acc[k].1 += 1;
}

/// One episode of random actions. Always learns; scores only if `acc` is given.
fn episode(seed: u64, cont: &mut Contingency, r: &mut Rng, mut acc: Option<&mut Acc>) {
    let mut w = World::new(seed);
    let mut prev = w.frame();
    let mut trace = vec![0f32; NP * NP];
    for _ in 0..EP_LEN {
        let a = r.below(ACTIONS);
        let (old_body, old_dis) = (w.body, w.distractors.clone());
        let pushed = w.step(a);
        let next = w.frame();
        let flows = flow(&prev, &next);
        let pmi: Vec<f32> = flows.iter().map(|&f| cont.pmi(a, f)).collect();
        trace = carry(&trace, &flows, &pmi);
        cont.learn(a, &flows);
        if let Some(acc) = acc.as_deref_mut() {
            if a != NOOP {
                // Ground truth below is used for scoring only.
                acc.frames += 1;
                let motion: Vec<f32> = flows.iter().map(|&f| if f == UNMATCHED { 0.0 } else { let (x, y) = disp(f); ((x * x + y * y) as f32).sqrt() }).collect();
                let change: Vec<f32> = (0..NP * NP)
                    .map(|p| {
                        let (px, py) = (p % NP, p / NP);
                        let row = |y: usize| ((py * P + y) * PX + px * P) * 3..((py * P + y) * PX + px * P + P) * 3;
                        (0..P).flat_map(row).map(|i| (next[i] - prev[i]).abs()).sum()
                    })
                    .collect();
                let est = [argmax(&trace, r), argmax(&pmi, r), r.below(NP * NP), argmax(&motion, r), argmax(&change, r)];
                for (m, &e) in est.iter().enumerate() {
                    acc.hits[m] += near(e, w.body) as usize;
                }
                let mut class = vec![3usize; NP * NP];
                for &p in &w.items {
                    class[pid(p)] = 4;
                }
                for p in old_dis.iter().chain(&w.distractors) {
                    class[pid(*p)] = usize::MAX; // moving or vacated distractor cells: only the current one is scored
                }
                for &p in &w.blocks {
                    class[pid(p)] = usize::MAX;
                }
                for &p in &w.distractors {
                    class[pid(p)] = 2;
                }
                if let Some(i) = pushed {
                    class[pid(w.blocks[i])] = 1;
                    acc.pushes += 1;
                }
                if old_body != w.body {
                    class[pid(old_body)] = 5;
                }
                class[pid(w.body)] = 0;
                for p in 0..NP * NP {
                    if (p % NP) % (NP - 1) == 0 || (p / NP) % (NP - 1) == 0 || class[p] == usize::MAX {
                        continue; // walls and unclassified cells
                    }
                    add(&mut acc.pmi, class[p], pmi[p]);
                    add(&mut acc.trace, class[p], trace[p]);
                }
            }
        }
        prev = next;
    }
}

struct SeedResult {
    acc: Vec<f32>,
    pmi: Vec<f32>,
    trace: Vec<f32>,
    frames: usize,
    pushes: usize,
}

fn run(seed: u64) -> SeedResult {
    let mut cont = Contingency::new();
    let mut r = Rng::new(seed.wrapping_mul(7919) + 3);
    for ep in 0..TRAIN_EPISODES {
        episode(seed * 1000 + ep as u64, &mut cont, &mut r, None);
    }
    let mut acc = Acc { hits: [0; N_METHODS], frames: 0, pmi: [(0.0, 0); 6], trace: [(0.0, 0); 6], pushes: 0 };
    for ep in 0..TEST_EPISODES {
        // Held-out worlds: new layouts, body/distractor textures, background. Never used in training.
        episode(1_000_000 + seed * 1000 + ep as u64, &mut cont, &mut r, Some(&mut acc));
    }
    let mean = |v: &[(f64, usize); 6]| v.iter().map(|&(s, n)| if n == 0 { f32::NAN } else { (s / n as f64) as f32 }).collect();
    SeedResult { acc: acc.hits.iter().map(|&h| h as f32 / acc.frames as f32).collect(), pmi: mean(&acc.pmi), trace: mean(&acc.trace), frames: acc.frames, pushes: acc.pushes }
}

pub fn main(seeds: &[u64]) {
    let start = std::time::Instant::now();
    let rs: Vec<SeedResult> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds.iter().map(|&s| sc.spawn(move || run(s))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("L1 self-discovery. Training seeds {seeds:?}: {} random-action steps each, then {} held-out test steps (fresh worlds), learning on. mean [min,max] over seeds.", TRAIN_EPISODES * EP_LEN, TEST_EPISODES * EP_LEN);
    println!("Scored frames (action != no-op): {:?}; push frames: {:?}. Chance of 'within 1 patch' for a uniform guess ~ {:.3}.", rs.iter().map(|r| r.frames).collect::<Vec<_>>(), rs.iter().map(|r| r.pushes).collect::<Vec<_>>(), 9.0 / (NP * NP) as f32);
    println!("\n| method | self-localization accuracy (within 1 patch) |\n|---|---|");
    for (m, name) in METHODS.iter().enumerate() {
        println!("| {name} | {} |", stats(&rs.iter().map(|r| r.acc[m]).collect::<Vec<_>>()));
    }
    println!("\n| patch class | controllability, bits/frame (pmi) | trace |\n|---|---|---|");
    for (k, name) in CLASSES.iter().enumerate() {
        println!("| {name} | {} | {} |", stats(&rs.iter().map(|r| r.pmi[k]).collect::<Vec<_>>()), stats(&rs.iter().map(|r| r.trace[k]).collect::<Vec<_>>()));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{FRAME, neighbor};

    fn noisy_texture(r: &mut Rng) -> Vec<f32> {
        (0..FRAME).map(|_| r.uniform()).collect()
    }

    #[test]
    fn flow_recovers_a_known_shift() {
        let mut r = Rng::new(4);
        let a = noisy_texture(&mut r);
        // Shift the whole image one patch right and one down, plus noise and a brightness change.
        let mut b = vec![0f32; FRAME];
        for y in 0..PX {
            for x in 0..PX {
                for c in 0..3 {
                    let src = if x >= P && y >= P { a[((y - P) * PX + x - P) * 3 + c] } else { r.uniform() };
                    b[(y * PX + x) * 3 + c] = 1.1 * src + 0.02 * (r.uniform() - 0.5);
                }
            }
        }
        let f = flow(&a, &b);
        let right_down = 8; // (dx, dy) = (1, 1)
        assert_eq!(disp(right_down), (1, 1));
        for py in 1..NP {
            for px in 1..NP {
                assert_eq!(f[py * NP + px], right_down, "patch ({px},{py})");
            }
        }
        assert!(flow(&a, &a).iter().all(|&s| s == STILL));
    }

    #[test]
    fn pmi_is_zero_when_flow_ignores_action_and_positive_when_it_follows_it() {
        let mut r = Rng::new(1);
        let (mut indep, mut dep) = (Contingency::new(), Contingency::new());
        for _ in 0..200_000 {
            let a = r.below(ACTIONS);
            indep.learn(a, &[r.below(NF) as u8]);
            let follows = [1u8, 7, 3, 5, STILL][a]; // up, down, left, right, still
            dep.learn(a, &[if r.uniform() < 0.9 { follows } else { r.below(NF) as u8 }]);
        }
        for a in 0..ACTIONS {
            for f in 0..NF as u8 {
                assert!(indep.pmi(a, f).abs() < 0.1, "a={a} f={f}: {}", indep.pmi(a, f));
            }
        }
        assert!(dep.pmi(0, 1) > 2.0 && dep.pmi(3, 5) > 2.0, "{} {}", dep.pmi(0, 1), dep.pmi(3, 5));
        assert!(dep.pmi(0, 7) < 0.0);
    }

    #[test]
    fn flow_symbols_match_world_moves() {
        // The disp() convention agrees with the world's action directions.
        for (a, f) in [(0, 1u8), (1, 7), (2, 3), (3, 5)] {
            let n = neighbor((5, 5), a);
            assert_eq!(disp(f), (n.0 as isize - 5, n.1 as isize - 5));
        }
    }
}
