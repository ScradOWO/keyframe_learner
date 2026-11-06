//! L3: interaction by choice. Does an agent that goes and touches the things it knows least about
//! discover "pushable" as a kind, where a random walker does not?
//!
//! Protocol: L1 training as before (20k random-action steps per seed). Then an L3 phase of EPISODES
//! fresh worlds x 200 steps per policy, with the same worlds, the same L1 counts and the same action RNG
//! for both policies. Learning stays on; the L2b tracker runs; tracks of all L3 episodes are clustered
//! by L2's procedure and scored against ground truth (scoring only).
//!
//! Curious policy (`act`), reading only `Belief` (learner state, no `Truth` reachable):
//! - "Me" = L1's self estimate, the argmax of the controllability trace.
//! - Candidate things: live L2b tracks (missed <= CARRY_N), plus small connected blobs of salient
//!   patches (patch mean color far from the frame's median patch color; at most MAX_THING patches, so the
//!   wall ring is "the room", not a thing) that no track holds. Blobs exist so that things which have
//!   never moved, and so have no track, can be targets at all.
//! - Each thing has a contact-outcome model, "does it move when I am next to it?": Laplace counts of
//!   (contacts, moves on contact). For tracks these are L2's own counts; for untracked blobs, counts are
//!   kept per patch location within an episode (a still thing stays put; once it moves it becomes a track).
//! - Target = the thing with the highest expected compression progress of its next contact outcome
//!   (expected KL from the current to the updated Laplace predictive, in bits); ties go to the nearest.
//! - Navigation: greedy step along the larger axis toward the nearest footprint patch, which ends in
//!   walking into it (a push attempt). With probability EPS, or with no target, a random action.
//!
//! Settings below were fixed before any L3 result was seen.

use crate::l1::{self, Contingency, Mode, NP, P, carry, see};
use crate::l2::{self, CARRY_N, Tracker, moving, patch_owners};
use crate::pixel::{ACTIONS, CELL, NOOP, Pos, Room, SubWorld, Truth, World};
use crate::stats;
use keyframe::model::Rng;

const EPISODES: usize = 25; // L3 phase per policy: 25 x 200 = 5,000 steps in fresh worlds
pub(crate) const EPS: f32 = 0.2; // random-action probability of the curious policy (unsticks greedy navigation)
const SAL: f32 = 0.3; // saliency: distance of a patch's mean color to the median patch color, brightness-normalized units
pub(crate) const MAX_THING: usize = 6; // blobs larger than this many patches are not things

/// Expected compression progress (bits) from one more contact outcome, Laplace estimator, k moves in n contacts.
pub fn progress(n: usize, k: usize) -> f32 {
    let p = (k + 1) as f64 / (n + 2) as f64;
    let kl = |q: f64| q * (q / p).log2() + (1.0 - q) * ((1.0 - q) / (1.0 - p)).log2();
    (p * kl((k + 2) as f64 / (n + 3) as f64) + (1.0 - p) * kl((k + 1) as f64 / (n + 3) as f64)) as f32
}

/// A candidate thing as the learner sees it: footprint patches, contacts, moves on contact.
pub struct Thing {
    pub foot: Vec<usize>,
    pub n: usize,
    pub k: usize,
}

/// Everything the policy may look at. Built from learner state only; holds no `Truth`.
pub struct Belief {
    pub me: usize,
    pub things: Vec<Thing>,
}

fn dist(me: usize, p: usize) -> usize {
    (p % NP).abs_diff(me % NP) + (p / NP).abs_diff(me / NP)
}

/// The least-known thing (highest expected progress, then nearest), excluding whatever holds "me".
pub fn target(b: &Belief) -> Option<&Thing> {
    let near = |t: &Thing| t.foot.iter().map(|&p| dist(b.me, p)).min().unwrap_or(usize::MAX);
    b.things.iter().filter(|t| !t.foot.is_empty() && !t.foot.contains(&b.me)).max_by(|x, y| progress(x.n, x.k).total_cmp(&progress(y.n, y.k)).then(near(y).cmp(&near(x))))
}

/// The curious policy. Takes only learner state.
pub fn act(b: &Belief, r: &mut Rng) -> usize {
    let explore = r.uniform() < EPS;
    let Some(t) = target(b).filter(|_| !explore) else { return r.below(ACTIONS) };
    let q = *t.foot.iter().min_by_key(|&&p| dist(b.me, p)).unwrap();
    let (dx, dy) = ((q % NP) as isize - (b.me % NP) as isize, (q / NP) as isize - (b.me / NP) as isize);
    if dx.abs() >= dy.abs() { if dx > 0 { 3 } else { 2 } } else if dy > 0 { 1 } else { 0 }
}

/// Diagnostic mirror of the greedy branch of `act`: (action, nearest footprint patch of `t`). Not used by the policy.
pub(crate) fn act_greedy_q(me: usize, t: &Thing) -> (usize, usize) {
    let q = *t.foot.iter().min_by_key(|&&p| dist(me, p)).unwrap();
    let (dx, dy) = ((q % NP) as isize - (me % NP) as isize, (q / NP) as isize - (me / NP) as isize);
    (if dx.abs() >= dy.abs() { if dx > 0 { 3 } else { 2 } } else if dy > 0 { 1 } else { 0 }, q)
}

/// Small 4-connected blobs of salient patches in a frame.
pub fn blobs(frame: &[f32]) -> Vec<Vec<usize>> {
    let sal = salient(frame);
    let mut seen = vec![false; NP * NP];
    let mut out = Vec::new();
    for p in 0..NP * NP {
        if !sal[p] || seen[p] {
            continue;
        }
        let (mut blob, mut stack) = (vec![], vec![p]);
        seen[p] = true;
        while let Some(q) = stack.pop() {
            blob.push(q);
            let (x, y) = (q % NP, q / NP);
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                let n = ny * NP + nx;
                if nx < NP && ny < NP && sal[n] && !seen[n] {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        if blob.len() <= MAX_THING {
            blob.sort();
            out.push(blob);
        }
    }
    out
}

/// Per patch: is its mean color far from the frame's median patch color?
pub fn salient(frame: &[f32]) -> Vec<bool> {
    let f = l1::normalized(frame);
    let mean: Vec<[f32; 3]> = (0..NP * NP)
        .map(|p| {
            let mut m = [0f32; 3];
            for y in 0..P {
                for x in 0..P {
                    let i = ((p / NP * P + y) * crate::pixel::PX + p % NP * P + x) * 3;
                    (0..3).for_each(|c| m[c] += f[i + c] / (P * P) as f32);
                }
            }
            m
        })
        .collect();
    let med: Vec<f32> = (0..3)
        .map(|c| {
            let mut v: Vec<f32> = mean.iter().map(|m| m[c]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        })
        .collect();
    mean.iter().map(|m| (0..3).map(|c| (m[c] - med[c]).powi(2)).sum::<f32>().sqrt() > SAL).collect()
}

/// Builds the policy's view: live tracks with their contact counts, then untracked blobs with theirs.
pub(crate) fn belief(me: usize, tr: &Tracker, blobs: &[Vec<usize>], touch: &[(usize, usize)]) -> Belief {
    let mut foot = vec![Vec::new(); tr.tracks.len()];
    (0..NP * NP).for_each(|p| if let Some(k) = tr.labels[p] { foot[k].push(p) });
    let tracks = tr.tracks.iter().zip(foot).filter(|(t, f)| !t.dead && t.missed <= CARRY_N && !f.is_empty()).map(|(t, f)| Thing { foot: f, n: t.contact, k: t.contact_moved });
    let free = blobs.iter().filter(|b| b.iter().all(|&p| tr.labels[p].is_none())).map(|b| Thing { foot: b.clone(), n: touch[b[0]].0, k: touch[b[0]].1 });
    Belief { me, things: tracks.chain(free).collect() }
}

fn chebyshev1(a: usize, b: usize) -> bool {
    (a % NP).abs_diff(b % NP) <= 1 && (a / NP).abs_diff(b / NP) <= 1
}

/// Ground-truth contact: the boxes touch or overlap. Scoring only.
pub(crate) fn touching(a: Pos, b: Pos) -> bool {
    let (dx, dy) = (a.0.abs_diff(b.0), a.1.abs_diff(b.1));
    (dx <= CELL && dy < CELL) || (dy <= CELL && dx < CELL)
}

#[derive(Default)]
pub(crate) struct Score {
    pub steps: usize,
    pub contacts: [usize; 3], // steps touching >= 1 block, distractor, static item
    pub pushes: usize,
    pub frames: usize, // non-no-op frames
    pub hits: usize,   // self estimate within 1 patch of the body
    pub diag: [(f64, f64, usize); 5], // diagnostic, per true kind of clustered tracks: sum contacts, sum P(move|contact), count
}

/// Directed-contact aim: the patch "me" walks into with action `a` (None for no-op or off-grid). Learner state only.
pub fn aim(me: usize, a: usize) -> Option<usize> {
    let (x, y) = ((me % NP) as isize, (me / NP) as isize);
    let (ax, ay) = [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y), (-1, -1)][a];
    (ax >= 0 && ay >= 0 && ax < NP as isize && ay < NP as isize).then(|| ay as usize * NP + ax as usize)
}

pub(crate) fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, p| if v[p] > v[b] { p } else { b })
}

/// One L3 episode: policy acts, L1 learns, L2b tracks; Score and tracks are ground-truth scored afterwards.
/// `kinds`: Some = L3b kind-level curiosity (src/l3b.rs) instead of L3's instance-level one (only if `curious`).
pub(crate) fn episode<W: Room>(mut w: W, m: Mode, curious: bool, directed: bool, mut kinds: Option<&mut crate::l3b::Kinds>, cont: &mut Contingency, r: &mut Rng, sc: &mut Score) -> Tracker {
    let (mut prev, mut trace, mut tr) = (w.frame(), vec![0f32; NP * NP], Tracker::new());
    let mut touch = vec![(0usize, 0usize); NP * NP];
    for _ in 0..l1::EP_LEN {
        let me = argmax(&trace);
        let bl = if curious { blobs(&prev) } else { Vec::new() };
        let mut of = Vec::new(); // L3b: (track, kind) pairs the policy saw this step
        let a = match kinds.as_deref_mut().filter(|_| curious) {
            Some(km) => { let (b, o) = crate::l3b::belief(me, &tr, &bl, km); of = o; act(&b, r) }
            None if curious => act(&belief(me, &tr, &bl, &touch), r),
            None => r.below(ACTIONS),
        };
        let aim = aim(me, a);
        let touches = |b: &Vec<usize>| if directed { aim.is_some_and(|q| b.contains(&q)) } else { b.iter().any(|&p| chebyshev1(p, me)) };
        tr.aim = directed.then_some(aim);
        let pushed = w.step(a);
        let next = w.frame();
        let vis = see(m, &prev, &next);
        let pmi: Vec<f32> = vis.sym.iter().map(|&f| cont.pmi(a, f)).collect();
        let new_trace = carry(&trace, &vis.d, &pmi);
        cont.learn(a, &vis.sym);
        for b in bl.iter().filter(|b| b.iter().all(|&p| tr.labels[p].is_none()) && touches(b)) {
            touch[b[0]].0 += 1;
            touch[b[0]].1 += b.iter().any(|&p| moving(vis.d[p])) as usize;
            if let Some(km) = kinds.as_deref_mut() {
                km.still = (km.still.0 + 1, km.still.1 + b.iter().any(|&p| moving(vis.d[p])) as usize);
            }
        }
        let before: Vec<(usize, usize)> = of.iter().map(|&(i, _)| (tr.tracks[i].contact, tr.tracks[i].contact_moved)).collect();
        let t = w.truth();
        tr.step(&vis, &new_trace, me, &next, &patch_owners(&t), &l2::homes(&t));
        if let Some(km) = kinds.as_deref_mut() {
            km.learn(&of, &before, &tr.tracks);
        }
        sc.steps += 1;
        sc.pushes += pushed.is_some() as usize;
        for (i, v) in [&t.blocks, &t.distractors, &t.items].into_iter().enumerate() {
            sc.contacts[i] += v.iter().any(|&o| touching(t.body, o)) as usize;
        }
        if a != NOOP {
            sc.frames += 1;
            let (h, s) = (Truth::home(t.body), argmax(&new_trace));
            sc.hits += ((s % NP).abs_diff(h.0) <= 1 && (s / NP).abs_diff(h.1) <= 1) as usize;
        }
        (trace, prev) = (new_trace, next);
    }
    if let Some(km) = kinds {
        km.consolidate(&tr.tracks);
    }
    tr
}

fn arm(seed: u64, m: Mode, curious: bool, directed: bool, mut cont: Contingency) -> (Score, l2::SeedResult) {
    let mut r = Rng::new(seed ^ 0x0013_A3F0);
    let (mut sc, mut all) = (Score::default(), Vec::new());
    let (mut cov, mut pur) = ([(0usize, 0usize); 4], [(0usize, 0usize); 5]);
    for ep in 0..EPISODES as u64 {
        let s = 2_000_000 + seed * 1000 + ep; // fresh worlds, used by neither L1 training nor L1/L2 testing
        let tr = match m {
            Mode::Cells => episode(World::new(s), m, curious, directed, None, &mut cont, &mut r, &mut sc),
            Mode::Sub { .. } => episode(SubWorld::new(s), m, curious, directed, None, &mut cont, &mut r, &mut sc),
        };
        l2::tally(&tr, &mut cov, &mut pur);
        for t in tr.tracks.iter().filter(|t| t.frames >= 20) {
            let d = &mut sc.diag[l2::kind(t.majority().0)];
            (d.0, d.1, d.2) = (d.0 + t.contact as f64, d.1 + t.feats()[3] as f64, d.2 + 1);
        }
        all.extend(tr.tracks);
    }
    (sc, l2::cluster(seed, &all, cov, pur))
}

/// `directed`: post-hoc contact definition (added after the first L3 run), see `Tracker::aim`.
pub fn main(seeds: &[u64], m: Mode, directed: bool) {
    let start = std::time::Instant::now();
    let rs: Vec<[(Score, l2::SeedResult); 2]> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&s| {
                sc.spawn(move || {
                    let (cont, _) = l1::train(s, m);
                    std::thread::scope(|sc2| {
                        let c2 = cont.clone();
                        let h = sc2.spawn(move || arm(s, m, true, directed, c2));
                        [arm(s, m, false, directed, cont), h.join().unwrap()]
                    })
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("L3 interaction by choice, vision {m:?}, seeds {seeds:?}, contact {}: L1 training (random), then {EPISODES} fresh worlds x {} steps per policy. mean [min,max] over seeds.", if directed { "directed (POST-HOC)" } else { "within 1 patch (pre-registered)" }, l1::EP_LEN);
    println!("\n| policy | contacts/1000 steps: block | distractor | static item | pushes/1000 | self-localization (within 1 patch) | ARI behavior vs true kind | block tracks clustered | block share in main block cluster (its block purity) | block share outside still clusters | pushable kind discovered |\n|---|---|---|---|---|---|---|---|---|---|---|");
    for (i, name) in ["random", "curious (contact progress)"].iter().enumerate() {
        let col = |f: &dyn Fn(&Score, &l2::SeedResult) -> f32| stats(&rs.iter().map(|r| f(&r[i].0, &r[i].1)).collect::<Vec<_>>());
        let per_k = |n: usize, s: &Score| 1000.0 * n as f32 / s.steps as f32;
        println!(
            "| {name} | {} | {} | {} | {} | {} | {} | {:?} | {} ({}) | {} | {}/{} |",
            col(&|s, _| per_k(s.contacts[0], s)),
            col(&|s, _| per_k(s.contacts[1], s)),
            col(&|s, _| per_k(s.contacts[2], s)),
            col(&|s, _| per_k(s.pushes, s)),
            col(&|s, _| s.hits as f32 / s.frames as f32),
            col(&|_, c| c.ari as f32),
            rs.iter().map(|r| r[i].1.blocks).collect::<Vec<_>>(),
            col(&|_, c| c.block_share),
            col(&|_, c| c.block_purity),
            col(&|_, c| c.block_apart),
            rs.iter().filter(|r| r[i].1.pushable).count(),
            rs.len()
        );
    }
    println!("\nDiagnostic (added after the first L3 run): per true kind of clustered track, mean contacts per track / mean P(move|contact), seeds pooled.");
    for (i, name) in ["random", "curious"].iter().enumerate() {
        let cells: Vec<String> = (0..5).map(|kd| { let (n, p, c) = rs.iter().fold((0.0, 0.0, 0), |a, r| (a.0 + r[i].0.diag[kd].0, a.1 + r[i].0.diag[kd].1, a.2 + r[i].0.diag[kd].2)); format!("{}: {:.1} / {:.2} (n={c})", ["body", "block", "distractor", "static", "background"][kd], n / c.max(1) as f64, p / c.max(1) as f64) }).collect();
        println!("{name}: {}", cells.join("; "));
    }
    for (i, name) in ["random", "curious"].iter().enumerate() {
        println!("\n{name}: | seed | cluster | n | trace | moving | P(move|no contact) | P(move|contact) | true composition |");
        rs.iter().flat_map(|r| &r[i].1.table).for_each(|l| println!("{l}"));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_falls_with_contacts_and_is_highest_when_outcome_is_uncertain() {
        assert!(progress(0, 0) > progress(3, 0) && progress(3, 0) > progress(30, 0));
        assert!(progress(10, 5) > progress(10, 0), "an uncertain outcome is worth more than a settled one");
        assert!((progress(0, 0) - progress(0, 0)).abs() < 1e-9 && progress(1000, 0) < 1e-3);
    }

    #[test]
    fn target_is_the_least_known_thing_and_the_policy_walks_into_it() {
        let me = 5 * NP + 5;
        let b = Belief {
            me,
            things: vec![
                Thing { foot: vec![me + 1], n: 20, k: 0 },          // near, well known (never moves)
                Thing { foot: vec![me + 3 * NP], n: 0, k: 0 },      // farther, never touched
                Thing { foot: vec![me, me + NP], n: 0, k: 0 },      // holds "me": never a target
                Thing { foot: vec![me - 3 * NP - 3], n: 0, k: 0 },  // never touched but farther still
            ],
        };
        assert_eq!(target(&b).unwrap().foot, vec![me + 3 * NP]);
        let mut r = Rng::new(1);
        let acts: Vec<usize> = (0..200).map(|_| act(&b, &mut r)).collect();
        let down = acts.iter().filter(|&&a| a == 1).count();
        assert!(down > 150, "greedy step toward the target (down) except EPS random: {down}/200");
        assert_eq!(target(&Belief { me, things: vec![] }).map(|t| t.n), None);
    }

    #[test]
    fn policy_sees_learner_state_only() {
        // Structural: `act` takes a `Belief`, which is built from L1's trace, L2b's tracker labels and
        // contact counts, saliency blobs and touch counts. Ground-truth fields of the tracker (owner, cover)
        // do not change it.
        let mut tr = Tracker::new();
        let p = 4 * NP + 4;
        tr.labels[p] = Some(0);
        tr.tracks.push(l2::Track { frames: 1, contact: 2, contact_moved: 1, owner: vec![0; crate::pixel::N_OBJECTS + 1], ..Default::default() });
        let view = |tr: &Tracker| {
            let b = belief(0, tr, &[vec![9 * NP + 9]], &vec![(0, 0); NP * NP]);
            b.things.iter().map(|t| (t.foot.clone(), t.n, t.k)).collect::<Vec<_>>()
        };
        let before = view(&tr);
        tr.tracks[0].owner[3] = 99;
        tr.cover.push((0, Some(0)));
        assert_eq!(view(&tr), before);
        assert_eq!(before, vec![(vec![p], 2, 1), (vec![9 * NP + 9], 0, 0)]);
    }

    #[test]
    fn blobs_find_small_salient_things_but_not_the_wall_ring() {
        let mut w = World::new(3);
        w.distractors.clear();
        let f = w.frame();
        let bl = blobs(&f);
        assert!(bl.iter().all(|b| b.len() <= MAX_THING));
        assert!(bl.iter().all(|b| b.iter().all(|&p| p % NP != 0 && p / NP != 0)), "no wall patch in a thing");
    }
}
