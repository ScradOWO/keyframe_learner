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
//!
//! L1b (`l1 subpixel`): the same evaluation on `SubWorld` (1-px positions, 1-3 px/step, objects straddle
//! patches). Vision becomes per-patch block matching over pixel shifts in [-R, R]^2, quantized per axis to
//! {0, +-1 (1-2 px), +-2 (3-4 px)}: 25 symbols + UNMATCHED. Two matchers, both fixed before any subpixel
//! result was seen: `Sse` is L1's criterion unchanged (lowest SSE, UNMATCHED above MATCH_MSE); `Vote` picks
//! the shift with the most pixels that agree within VOTE_TOL, UNMATCHED under VOTE_MIN of 16, so a patch that
//! is half body and half background still gets the motion of its majority. The trace is carried by the
//! pixel displacement, bilinearly over the up-to-4 patches the source window overlaps.

use crate::pixel::{ACTIONS, CELL, NOOP, PX, Pos, Room, SubWorld, Truth, World};
use crate::stats;
use keyframe::model::Rng;

pub const P: usize = CELL; // patch side in pixels (patches happen to align with world cells; see report)
pub const NP: usize = PX / P; // patches per side
pub const NF: usize = 10; // 9 displacements + UNMATCHED
pub const STILL: u8 = 4; // displacement (0,0)
pub const UNMATCHED: u8 = 9;
pub(crate) const MATCH_MSE: f32 = 0.01; // best-match mean squared error above this = UNMATCHED

// Evaluation settings, fixed before any results were seen.
pub const EP_LEN: usize = 200;
const TRAIN_EPISODES: usize = 100; // N = 20,000 random-action learning steps per training seed
const TEST_EPISODES: usize = 10; // 2,000 test steps, fresh worlds, learning continues
const LAMBDA: f32 = 0.8;
// L1b settings, fixed before any subpixel result was seen.
pub const R: isize = 4; // pixel search radius
pub const VOTE_TOL: f32 = 0.05; // a pixel agrees if its 3-channel squared error (brightness-normalized) is under this
const VOTE_MIN: usize = 8; // fewer agreeing pixels (of P*P) than this = UNMATCHED

/// What vision runs on which world. `SubCoarse` = post-hoc direction-only symbols (see main).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Cells,
    Sub { vote: bool, coarse: bool },
}

impl Mode {
    pub fn nf(self) -> usize {
        match self {
            Mode::Sub { coarse: false, .. } => 26,
            _ => NF,
        }
    }
    pub fn quant(self, d: Option<(isize, isize)>) -> u8 {
        let Some((x, y)) = d else { return self.nf() as u8 - 1 };
        let q = |v: isize| v.signum() * ((v.abs() + 1) / 2); // 0 -> 0, 1..2 -> 1, 3..4 -> 2
        match self {
            Mode::Sub { coarse: false, .. } => ((q(x) + 2) + 5 * (q(y) + 2)) as u8,
            _ => ((x.signum() + 1) + 3 * (y.signum() + 1)) as u8, // same convention as disp()
        }
    }
}

/// One frame of innate vision: a flow symbol per patch and its pixel displacement (None = UNMATCHED).
pub struct Vis {
    pub sym: Vec<u8>,
    pub d: Vec<Option<(isize, isize)>>,
}

pub fn see(m: Mode, prev: &[f32], next: &[f32]) -> Vis {
    match m {
        Mode::Cells => {
            let sym = flow(prev, next);
            let d = sym.iter().map(|&f| (f != UNMATCHED).then(|| (disp(f).0 * P as isize, disp(f).1 * P as isize))).collect();
            Vis { sym, d }
        }
        Mode::Sub { vote, .. } => {
            let d = flow_px(prev, next, vote);
            Vis { sym: d.iter().map(|&d| m.quant(d)).collect(), d }
        }
    }
}

/// Per patch of `next`: pixel shift (dx, dy) in [-R, R]^2 it came from in `prev`, or None (UNMATCHED).
/// Shifts are tried in order of |dx|+|dy|, and only a strictly better score replaces the best so far.
pub fn flow_px(prev: &[f32], next: &[f32], vote: bool) -> Vec<Option<(isize, isize)>> {
    let (a, b) = (normalized(prev), normalized(next));
    let mut shifts: Vec<(isize, isize)> = (-R..=R).flat_map(|y| (-R..=R).map(move |x| (x, y))).collect();
    shifts.sort_by_key(|&(x, y)| x.abs() + y.abs());
    (0..NP * NP)
        .map(|p| {
            let (x0, y0) = ((p % NP * P) as isize, (p / NP * P) as isize);
            let mut best = (f32::MAX, (0, 0));
            for &(dx, dy) in &shifts {
                let (sx, sy) = (x0 - dx, y0 - dy);
                if sx < 0 || sy < 0 || sx > (PX - P) as isize || sy > (PX - P) as isize {
                    continue;
                }
                let mut score = 0f32; // SSE, or minus the number of agreeing pixels
                for y in 0..P {
                    for x in 0..P {
                        let i = ((y0 as usize + y) * PX + x0 as usize + x) * 3;
                        let j = ((sy as usize + y) * PX + sx as usize + x) * 3;
                        let e: f32 = (0..3).map(|c| (b[i + c] - a[j + c]).powi(2)).sum();
                        score += if vote { -((e < VOTE_TOL) as u8 as f32) } else { e };
                    }
                }
                if score < best.0 {
                    best = (score, (dx, dy));
                }
            }
            let ok = if vote { -best.0 >= VOTE_MIN as f32 } else { best.0 / (P * P * 3) as f32 <= MATCH_MSE };
            ok.then_some(best.1)
        })
        .collect()
}

/// The patches a P x P window with top-left pixel (sx, sy) overlaps, with overlap fractions.
pub fn overlaps(sx: isize, sy: isize) -> impl Iterator<Item = (usize, f32)> {
    let split = |s: isize| {
        let (q, r) = (s.div_euclid(P as isize) as usize, s.rem_euclid(P as isize) as f32 / P as f32);
        [(q, 1.0 - r), (q + 1, r)]
    };
    let (xs, ys) = (split(sx), split(sy));
    ys.into_iter().flat_map(move |(qy, wy)| xs.into_iter().map(move |(qx, wx)| (qy * NP + qx, wx * wy))).filter(|&(_, w)| w > 0.0)
}

/// Displacement (dx, dy) of flow symbol `f` (0..9).
pub fn disp(f: u8) -> (isize, isize) {
    (f as isize % 3 - 1, f as isize / 3 - 1)
}

pub fn normalized(f: &[f32]) -> Vec<f32> {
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
#[derive(Clone)]
pub struct Contingency {
    c: Vec<Vec<f64>>, // [action][flow symbol]
}

impl Contingency {
    pub fn new(nf: usize) -> Self {
        Contingency { c: vec![vec![0.0; nf]; ACTIONS] }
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
        let nf = self.c[0].len() as f64;
        (((self.c[a][f] + 1.0) / (na + nf)).log2() - ((cf + 1.0) / (n + nf)).log2()) as f32
    }
    /// L5's learned self-motion: the shift that action `a` adds most often, in patches per frame beyond its rate
    /// under the other actions; None ("this action does not move me") unless that excess is over `min_excess`.
    /// An excess, not pmi: under Laplace smoothing a never-seen symbol has positive pmi for every action.
    /// Cell-world symbols (9 shifts + unmatched), or L1b's 25 subpixel symbols decoded to a direction (L5c subpixel).
    pub fn motion(&self, a: usize, min_excess: f64) -> Option<(isize, isize)> {
        let sub = self.c[0].len() == Mode::Sub { vote: true, coarse: false }.nf();
        let (n, still) = if sub { (25u8, 12u8) } else { (9u8, STILL) };
        let dec = |f: u8| if sub { (((f % 5) as isize - 2).signum(), ((f / 5) as isize - 2).signum()) } else { disp(f) };
        let na: f64 = self.c[a].iter().sum();
        let rest: f64 = self.c.iter().flatten().sum::<f64>() - na;
        let excess = |f: usize| {
            let other: f64 = self.c.iter().map(|r| r[f]).sum::<f64>() - self.c[a][f];
            (self.c[a][f] / na.max(1.0) - other / rest.max(1.0)) * (NP * NP) as f64
        };
        (0..n).filter(|&f| f != still).map(|f| (f, excess(f as usize))).max_by(|x, y| x.1.total_cmp(&y.1)).filter(|x| x.1 > min_excess).map(|x| dec(x.0))
    }
}

/// Carry the trace along the flow (pixel displacement, bilinear over source patches), add this frame's
/// controllability. With whole-patch shifts (the cell world) this is an exact one-patch copy.
pub fn carry(trace: &[f32], d: &[Option<(isize, isize)>], pmi: &[f32]) -> Vec<f32> {
    (0..NP * NP)
        .map(|p| {
            let old = match d[p] {
                None => 0.0,
                Some((dx, dy)) => overlaps((p % NP * P) as isize - dx, (p / NP * P) as isize - dy).map(|(q, w)| w * trace[q]).sum(),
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
pub fn argmax(v: &[f32], r: &mut Rng) -> usize {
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

/// What one step of an episode shows: ground truth before/after (scoring only) and what the learner computed.
pub struct Step<'a> {
    pub a: usize,
    pub before: Truth,
    pub after: Truth,
    pub pushed: Option<usize>,
    pub prev: &'a [f32],
    pub next: &'a [f32],
    pub vis: &'a Vis,
    pub pmi: &'a [f32],
    pub trace: &'a [f32],
    pub trace_before: &'a [f32],
}

/// One episode of random actions in world `w`. Always learns; `score` sees every step.
pub fn episode<W: Room>(mut w: W, m: Mode, cont: &mut Contingency, r: &mut Rng, mut score: impl FnMut(&Step, &mut Rng)) {
    let mut prev = w.frame();
    let mut trace = vec![0f32; NP * NP];
    for _ in 0..EP_LEN {
        let a = r.below(ACTIONS);
        let before = w.truth();
        let pushed = w.step(a);
        let next = w.frame();
        let vis = see(m, &prev, &next);
        let pmi: Vec<f32> = vis.sym.iter().map(|&f| cont.pmi(a, f)).collect();
        let new_trace = carry(&trace, &vis.d, &pmi);
        cont.learn(a, &vis.sym);
        score(&Step { a, before, after: w.truth(), pushed, prev: &prev, next: &next, vis: &vis, pmi: &pmi, trace: &new_trace, trace_before: &trace }, r);
        trace = new_trace;
        prev = next;
    }
}

/// Runs `episode` on the world kind that `m` calls for.
pub fn episode_in(seed: u64, m: Mode, cont: &mut Contingency, r: &mut Rng, score: impl FnMut(&Step, &mut Rng)) {
    match m {
        Mode::Cells => episode(World::new(seed), m, cont, r, score),
        Mode::Sub { .. } => episode(SubWorld::new(seed), m, cont, r, score),
    }
}

/// L1's scoring of one step (ground truth used for scoring only).
fn score(s: &Step, acc: &mut Acc, r: &mut Rng) {
    if s.a == NOOP {
        return;
    }
    let home = |v: &[Pos]| v.iter().map(|&p| Truth::home(p)).collect::<Vec<Pos>>();
    let (old_body, old_dis) = (Truth::home(s.before.body), home(&s.before.distractors));
    let (body, blocks, dis, items) = (Truth::home(s.after.body), home(&s.after.blocks), home(&s.after.distractors), home(&s.after.items));
    let (prev, next, trace, pmi) = (s.prev, s.next, s.trace, s.pmi);
    acc.frames += 1;
    let motion: Vec<f32> = s.vis.d.iter().map(|&d| d.map_or(0.0, |(x, y)| ((x * x + y * y) as f32).sqrt())).collect();
    let change: Vec<f32> = (0..NP * NP)
        .map(|p| {
            let (px, py) = (p % NP, p / NP);
            let row = |y: usize| ((py * P + y) * PX + px * P) * 3..((py * P + y) * PX + px * P + P) * 3;
            (0..P).flat_map(row).map(|i| (next[i] - prev[i]).abs()).sum()
        })
        .collect();
    let est = [argmax(trace, r), argmax(pmi, r), r.below(NP * NP), argmax(&motion, r), argmax(&change, r)];
    for (m, &e) in est.iter().enumerate() {
        acc.hits[m] += near(e, body) as usize;
    }
    let mut class = vec![3usize; NP * NP];
    for &p in &items {
        class[pid(p)] = 4;
    }
    for p in old_dis.iter().chain(&dis) {
        class[pid(*p)] = usize::MAX; // moving or vacated distractor cells: only the current one is scored
    }
    for &p in &blocks {
        class[pid(p)] = usize::MAX;
    }
    for &p in &dis {
        class[pid(p)] = 2;
    }
    if let Some(i) = s.pushed {
        class[pid(blocks[i])] = 1;
        acc.pushes += 1;
    }
    if old_body != body {
        class[pid(old_body)] = 5;
    }
    class[pid(body)] = 0;
    for p in 0..NP * NP {
        if (p % NP) % (NP - 1) == 0 || (p / NP) % (NP - 1) == 0 || class[p] == usize::MAX {
            continue; // walls and unclassified cells
        }
        add(&mut acc.pmi, class[p], pmi[p]);
        add(&mut acc.trace, class[p], trace[p]);
    }
}

struct SeedResult {
    acc: Vec<f32>,
    pmi: Vec<f32>,
    trace: Vec<f32>,
    frames: usize,
    pushes: usize,
}

/// L1's training phase: TRAIN_EPISODES random-action episodes. Returns the learned counts and the action stream.
pub fn train(seed: u64, m: Mode) -> (Contingency, Rng) {
    let mut cont = Contingency::new(m.nf());
    let mut r = Rng::new(seed.wrapping_mul(7919) + 3);
    for ep in 0..TRAIN_EPISODES {
        episode_in(seed * 1000 + ep as u64, m, &mut cont, &mut r, |_, _| {});
    }
    (cont, r)
}

/// Held-out test world seeds: new layouts, body/distractor textures, background. Never used in training.
pub fn test_seeds(seed: u64) -> impl Iterator<Item = u64> {
    (0..TEST_EPISODES as u64).map(move |ep| 1_000_000 + seed * 1000 + ep)
}

fn run(seed: u64, m: Mode) -> SeedResult {
    let (mut cont, mut r) = train(seed, m);
    let mut acc = Acc { hits: [0; N_METHODS], frames: 0, pmi: [(0.0, 0); 6], trace: [(0.0, 0); 6], pushes: 0 };
    for s in test_seeds(seed) {
        episode_in(s, m, &mut cont, &mut r, |st, r| score(st, &mut acc, r));
    }
    let mean = |v: &[(f64, usize); 6]| v.iter().map(|&(s, n)| if n == 0 { f32::NAN } else { (s / n as f64) as f32 }).collect();
    SeedResult { acc: acc.hits.iter().map(|&h| h as f32 / acc.frames as f32).collect(), pmi: mean(&acc.pmi), trace: mean(&acc.trace), frames: acc.frames, pushes: acc.pushes }
}

pub fn main(seeds: &[u64], modes: &[Mode]) {
    let start = std::time::Instant::now();
    for &m in modes {
        report(seeds, m);
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

fn report(seeds: &[u64], m: Mode) {
    let rs: Vec<SeedResult> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds.iter().map(|&s| sc.spawn(move || run(s, m))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    if m != Mode::Cells {
        println!("\n## L1b, subpixel world, vision {m:?}");
    }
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
        let (mut indep, mut dep) = (Contingency::new(NF), Contingency::new(NF));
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

    fn shifted(a: &[f32], dx: usize, dy: usize, r: &mut Rng) -> Vec<f32> {
        let mut b = vec![0f32; FRAME];
        for y in 0..PX {
            for x in 0..PX {
                for c in 0..3 {
                    let src = if x >= dx && y >= dy { a[((y - dy) * PX + x - dx) * 3 + c] } else { r.uniform() };
                    b[(y * PX + x) * 3 + c] = 0.9 * src + 0.02 * (r.uniform() - 0.5);
                }
            }
        }
        b
    }

    #[test]
    fn pixel_flow_recovers_a_subpatch_shift_with_both_matchers() {
        let mut r = Rng::new(5);
        let a = noisy_texture(&mut r);
        let b = shifted(&a, 2, 1, &mut r);
        for vote in [false, true] {
            let f = flow_px(&a, &b, vote);
            for py in 1..NP {
                for px in 1..NP {
                    assert_eq!(f[py * NP + px], Some((2, 1)), "vote={vote} patch ({px},{py})");
                }
            }
            assert!(flow_px(&a, &a, vote).iter().all(|&d| d == Some((0, 0))));
        }
        let m = Mode::Sub { vote: true, coarse: false };
        assert_eq!(m.quant(Some((2, 1))), (3 + 5 * 3) as u8);
        assert_eq!(m.quant(Some((-3, 0))), (0 + 5 * 2) as u8);
        assert_eq!(m.quant(None), 25);
        assert_eq!(Mode::Sub { vote: true, coarse: true }.quant(Some((2, -1))), 2);
    }

    #[test]
    fn vote_matcher_follows_the_majority_of_a_mixed_patch() {
        // Patch (5,5): its left 3 columns move with a 1-px-right shift, the rest stays.
        let mut r = Rng::new(6);
        let a = noisy_texture(&mut r);
        let mut b = a.clone();
        for y in 20..24 {
            for x in 20..23 {
                for c in 0..3 {
                    b[(y * PX + x) * 3 + c] = a[(y * PX + x - 1) * 3 + c];
                }
            }
        }
        // Column 23 still matches with the still hypothesis, columns 20-22 only with (1,0).
        assert_eq!(flow_px(&a, &b, true)[5 * NP + 5], Some((1, 0)));
        assert_eq!(flow_px(&a, &b, false)[5 * NP + 5], None, "plain SSE calls a mixed patch unmatched");
    }

    #[test]
    fn carry_is_exact_for_whole_patches_and_bilinear_between() {
        let mut t = vec![0f32; NP * NP];
        t[5 * NP + 5] = 1.0;
        let pmi = vec![0f32; NP * NP];
        let mut d = vec![Some((0, 0)); NP * NP];
        d[5 * NP + 6] = Some((P as isize, 0));
        assert_eq!(carry(&t, &d, &pmi)[5 * NP + 6], LAMBDA);
        d[5 * NP + 6] = Some((2, 0)); // half from (5,5), half from (6,5)
        assert!((carry(&t, &d, &pmi)[5 * NP + 6] - 0.5 * LAMBDA).abs() < 1e-6);
    }
}
