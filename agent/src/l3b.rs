//! L3b: kind-level curiosity. L3's curious policy chased distractors because its curiosity was per
//! instance: every re-born distractor track started "unknown". Here curiosity is about kinds: "does this
//! KIND of thing move when I walk into it?". A new thing of a well-understood kind is not interesting.
//!
//! Kind memory (`Kinds`), learned online and kept across the episodes of a run (like L1's counts):
//! - An online prototype memory (leader clustering) over a track's passive behavior code: [mean L1 trace /
//!   TRACE_SCALE clipped to [-1, 1], fraction of frames moving, P(move | no contact)]. The contact outcome
//!   is NOT in the code: it is what the kind predicts.
//! - A track with >= MIN_OBS frames takes the kind of its nearest prototype (Euclidean). If none is within
//!   RADIUS and there are fewer than MAX_KINDS, it founds a new kind (grow on surprise). Tracks younger than
//!   MIN_OBS have no kind yet and are not targets.
//! - Untracked salient blobs (never seen to move, so they have no behavior code) share one fixed kind, "still thing".
//! - Each kind keeps Laplace counts of directed contacts and moves on contact, pooled over its members.
//! - At each episode end, every track with >= MIN_OBS frames nudges its nearest prototype toward its final
//!   code (rate 1 / tracks absorbed): a small "sleep".
//! Why not `keyframe::model::Model`: it is supervised (learn needs a label, kinds have none), works on
//! 8192-unit sparse codes for a 3-number input, and does not expose which keyframe matched, which is the
//! kind id needed here. The prototype memory keeps the keyframe idea (spawn on surprise, nudge on match)
//! in ~30 lines.
//!
//! Policy: L3's `target`/`act`, unchanged, on things whose (n, k) are their KIND's counts. So the target is
//! the thing whose kind has the highest expected compression progress about its contact outcome, and
//! things of the same kind tie exactly, so the nearest wins.
//!
//! Contact is directed for every arm (the thing is in the patch "me" walks into), pre-registered for L3b.
//! Settings below were fixed before any L3b result was seen.

use crate::l1::{self, Contingency, Mode, NP};
use crate::l2::{self, CARRY_N, Track, Tracker};
use crate::l3::{Belief, Score, Thing, episode};
use crate::pixel::{SubWorld, World};
use crate::stats;
use keyframe::model::Rng;

const MIN_OBS: usize = 5; // frames before a track inherits a kind
const RADIUS: f32 = 0.3; // max code distance to join a kind
const MAX_KINDS: usize = 8;
const TRACE_SCALE: f32 = 3.0; // the body's trace is about 3 bits in the cell world (L1)
const POLICIES: [&str; 3] = ["random", "L3 instance-curious", "L3b kind-curious"];

#[derive(Clone)]
pub struct Proto {
    pub c: [f32; 3],
    pub tracks: usize, // tracks absorbed at consolidation
    pub n: usize,      // directed contacts by members
    pub k: usize,      // of which the member moved
}

#[derive(Clone, Default)]
pub struct Kinds {
    pub protos: Vec<Proto>,
    pub still: (usize, usize), // contacts / moves of the "still thing" kind (untracked blobs)
}

pub fn code(t: &Track) -> [f32; 3] {
    let f = t.feats();
    [(f[0] / TRACE_SCALE).clamp(-1.0, 1.0), f[1], f[2]]
}

impl Kinds {
    fn nearest(&self, c: &[f32; 3]) -> Option<(usize, f32)> {
        self.protos.iter().enumerate().map(|(j, p)| (j, (0..3).map(|i| (c[i] - p.c[i]).powi(2)).sum::<f32>().sqrt())).min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// The track's kind, founding a new one if nothing is close. None while the track is younger than MIN_OBS.
    pub fn assign(&mut self, t: &Track) -> Option<usize> {
        if t.frames < MIN_OBS {
            return None;
        }
        let c = code(t);
        match self.nearest(&c) {
            Some((j, d)) if d <= RADIUS || self.protos.len() >= MAX_KINDS => Some(j),
            _ => {
                self.protos.push(Proto { c, tracks: 0, n: 0, k: 0 });
                Some(self.protos.len() - 1)
            }
        }
    }

    /// `assign` without founding: the kind the track would join now, None if it is too young or would found one.
    pub fn peek(&self, t: &Track) -> Option<usize> {
        if t.frames < MIN_OBS {
            return None;
        }
        self.nearest(&code(t)).filter(|&(_, d)| d <= RADIUS || self.protos.len() >= MAX_KINDS).map(|x| x.0)
    }

    /// Adds this step's contact outcomes of the tracks the policy saw to their kinds (`before`: counts before the step).
    pub fn learn(&mut self, of: &[(usize, usize)], before: &[(usize, usize)], tracks: &[Track]) {
        for (&(i, j), &(n0, k0)) in of.iter().zip(before) {
            self.protos[j].n += tracks[i].contact - n0;
            self.protos[j].k += tracks[i].contact_moved - k0;
        }
    }

    /// Episode-end consolidation: nudge each track's nearest prototype toward its code.
    pub fn consolidate(&mut self, tracks: &[Track]) {
        for t in tracks.iter().filter(|t| t.frames >= MIN_OBS) {
            let c = code(t);
            let Some((j, _)) = self.nearest(&c) else { continue };
            let p = &mut self.protos[j];
            p.tracks += 1;
            let a = 1.0 / p.tracks as f32;
            (0..3).for_each(|i| p.c[i] += a * (c[i] - p.c[i]));
        }
    }
}

/// The L3b policy view: live tracks with a kind carry that kind's counts; untracked blobs carry the "still"
/// kind's counts. Also returns (track, kind) for what was shown. Learner state only.
pub fn belief(me: usize, tr: &Tracker, blobs: &[Vec<usize>], km: &mut Kinds) -> (Belief, Vec<(usize, usize)>) {
    let mut foot = vec![Vec::new(); tr.tracks.len()];
    (0..NP * NP).for_each(|p| if let Some(k) = tr.labels[p] { foot[k].push(p) });
    let (mut things, mut of) = (Vec::new(), Vec::new());
    for (i, (t, f)) in tr.tracks.iter().zip(foot).enumerate().filter(|(_, (t, f))| !t.dead && t.missed <= CARRY_N && !f.is_empty()) {
        if let Some(j) = km.assign(t) {
            things.push(Thing { foot: f, n: km.protos[j].n, k: km.protos[j].k });
            of.push((i, j));
        }
    }
    things.extend(blobs.iter().filter(|b| b.iter().all(|&p| tr.labels[p].is_none())).map(|b| Thing { foot: b.clone(), n: km.still.0, k: km.still.1 }));
    (Belief { me, things }, of)
}

struct ArmResult {
    sc: Score,
    cl: l2::SeedResult,
    first: Option<usize>, // steps until the pushable rule first holds, checked at each episode end
    km: Kinds,
}

fn arm(seed: u64, m: Mode, policy: usize, mut cont: Contingency) -> ArmResult {
    let mut r = Rng::new(seed ^ 0x0013_A3F0); // same action RNG and worlds as L3
    let (mut sc, mut all, mut km, mut first) = (Score::default(), Vec::new(), Kinds::default(), None);
    let (mut cov, mut pur) = ([(0usize, 0usize); 4], [(0usize, 0usize); 5]);
    for ep in 0..25u64 {
        let s = 2_000_000 + seed * 1000 + ep;
        let k = (policy == 2).then_some(&mut km);
        let tr = match m {
            Mode::Cells => episode(World::new(s), m, policy > 0, true, k, &mut cont, &mut r, &mut sc),
            Mode::Sub { .. } => episode(SubWorld::new(s), m, policy > 0, true, k, &mut cont, &mut r, &mut sc),
        };
        l2::tally(&tr, &mut cov, &mut pur);
        all.extend(tr.tracks);
        // Online discovery: L3's pre-registered pushable rule on all tracks so far (needs >= 4 clusterable tracks).
        if first.is_none() && all.iter().filter(|t| t.frames >= 20).count() >= 4 && l2::cluster(seed, &all, cov, pur).pushable {
            first = Some((ep as usize + 1) * l1::EP_LEN);
        }
    }
    ArmResult { sc, cl: l2::cluster(seed, &all, cov, pur), first, km }
}

pub fn main(seeds: &[u64], m: Mode) {
    let start = std::time::Instant::now();
    let rs: Vec<Vec<ArmResult>> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&s| {
                sc.spawn(move || {
                    let (cont, _) = l1::train(s, m);
                    std::thread::scope(|sc2| {
                        let hs: Vec<_> = (0..3).map(|p| { let c = cont.clone(); sc2.spawn(move || arm(s, m, p, c)) }).collect();
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    })
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("L3b kind-level curiosity, vision {m:?}, seeds {seeds:?}, directed contact (pre-registered for L3b): L1 training (random), then 25 fresh worlds x {} steps per policy. mean [min,max] over seeds.", l1::EP_LEN);
    println!("\n| policy | contacts/1000 steps: block | distractor | static item | pushes/1000 | self-localization | ARI | block share in main block cluster (purity) | pushable kind discovered | steps to first discovery (per seed; checked every 200) |\n|---|---|---|---|---|---|---|---|---|---|");
    for (i, name) in POLICIES.iter().enumerate() {
        let col = |f: &dyn Fn(&ArmResult) -> f32| stats(&rs.iter().map(|r| f(&r[i])).collect::<Vec<_>>());
        let per_k = |n: usize, s: &Score| 1000.0 * n as f32 / s.steps as f32;
        let firsts: Vec<String> = rs.iter().map(|r| r[i].first.map_or("never".into(), |s| s.to_string())).collect();
        println!(
            "| {name} | {} | {} | {} | {} | {} | {} | {} ({}) | {}/{} | {} |",
            col(&|a| per_k(a.sc.contacts[0], &a.sc)),
            col(&|a| per_k(a.sc.contacts[1], &a.sc)),
            col(&|a| per_k(a.sc.contacts[2], &a.sc)),
            col(&|a| per_k(a.sc.pushes, &a.sc)),
            col(&|a| a.sc.hits as f32 / a.sc.frames as f32),
            col(&|a| a.cl.ari as f32),
            col(&|a| a.cl.block_share),
            col(&|a| a.cl.block_purity),
            rs.iter().filter(|r| r[i].cl.pushable).count(),
            rs.len(),
            firsts.join(", ")
        );
    }
    println!("\nL3b kind memory at the end (code = trace/{TRACE_SCALE}, moving, P(move|no contact); contacts n, moved k):");
    for (r, s) in rs.iter().zip(seeds) {
        let km = &r[2].km;
        let ks: Vec<String> = km.protos.iter().map(|p| format!("[{:.2} {:.2} {:.2}] {} tr, {}/{}", p.c[0], p.c[1], p.c[2], p.tracks, p.k, p.n)).collect();
        println!("seed {s}: still {}/{}; {}", km.still.1, km.still.0, ks.join("; "));
    }
    for (i, name) in POLICIES.iter().enumerate() {
        println!("\n{name}: | seed | cluster | n | trace | moving | P(move|no contact) | P(move|contact) | true composition |");
        rs.iter().flat_map(|r| &r[i].cl.table).for_each(|l| println!("{l}"));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l3::{aim, target};
    use crate::pixel::N_OBJECTS;

    fn track(frames: usize, trace: f64, moved: usize, free: usize, free_moved: usize, contact: usize) -> Track {
        Track { frames, trace: trace * frames as f64, moved, free, free_moved, contact, owner: vec![0; N_OBJECTS + 1], ..Default::default() }
    }

    #[test]
    fn new_track_inherits_nearest_kind_and_its_uncertainty() {
        let mut km = Kinds::default();
        km.protos.push(Proto { c: [0.0, 0.9, 0.9], tracks: 10, n: 40, k: 2 }); // moves by itself
        km.protos.push(Proto { c: [0.3, 0.1, 0.05], tracks: 10, n: 3, k: 2 }); // rarely moves, trace ~1 bit
        let young = track(MIN_OBS - 1, 1.0, 0, MIN_OBS - 1, 0, 0);
        assert_eq!(km.assign(&young), None, "too few observations: no kind yet");
        let t = track(10, 0.9, 1, 10, 0, 0); // code ~ [0.3, 0.1, 0.083]
        assert_eq!(km.assign(&t), Some(1));
        let mut tr = Tracker::new();
        tr.labels[3 * NP + 3] = Some(0);
        tr.tracks.push(t);
        let (b, of) = belief(0, &tr, &[], &mut km);
        assert_eq!(of, vec![(0, 1)]);
        assert_eq!((b.things[0].n, b.things[0].k), (3, 2), "the thing carries its kind's counts");
        let odd = track(10, -3.0, 5, 10, 0, 0); // far from both: founds a kind with no contacts
        assert_eq!(km.assign(&odd), Some(2));
        assert_eq!((km.protos[2].n, km.protos[2].k), (0, 0));
    }

    #[test]
    fn target_prefers_most_uncertain_kind_over_most_uncertain_instance() {
        let me = 5 * NP + 5;
        let mut km = Kinds::default();
        km.protos.push(Proto { c: [0.0, 0.9, 0.9], tracks: 50, n: 200, k: 6 }); // well understood
        km.protos.push(Proto { c: [0.3, 0.1, 0.05], tracks: 3, n: 4, k: 2 }); // uncertain
        let mut tr = Tracker::new();
        // track 0: new instance (0 contacts) of the well-understood kind, nearest to me
        tr.tracks.push(track(10, 0.0, 9, 10, 9, 0));
        tr.labels[me + 1] = Some(0);
        // tracks 1, 2: instances of the uncertain kind, each touched often; 2 is nearer than 1
        let mut t1 = track(10, 0.9, 1, 10, 0, 30);
        t1.contact_moved = 15;
        tr.tracks.extend([t1.clone(), t1]);
        tr.labels[me + 4 * NP] = Some(1);
        tr.labels[me + 3] = Some(2);
        let (b, _) = belief(me, &tr, &[], &mut km);
        assert_eq!(target(&b).unwrap().foot, vec![me + 3], "uncertain kind, nearest instance");
        // L3's instance-level belief picks the untouched instance of the well-known kind instead.
        let inst = crate::l3::Belief { me, things: tr.tracks.iter().enumerate().map(|(i, t)| Thing { foot: (0..NP * NP).filter(|&p| tr.labels[p] == Some(i)).collect(), n: t.contact, k: t.contact_moved }).collect() };
        assert_eq!(target(&inst).unwrap().foot, vec![me + 1]);
    }

    #[test]
    fn directed_contact_uses_learner_state_only() {
        let me = 4 * NP + 4;
        assert_eq!([0, 1, 2, 3, 4].map(|a| aim(me, a)), [Some(me - NP), Some(me + NP), Some(me - 1), Some(me + 1), None]);
        assert_eq!(aim(0, 0), None);
        assert_eq!(aim(NP - 1, 3), None);
        // Tracker contact counts under directed contact do not change with ground truth (owner, homes).
        let mut w = World::new(5);
        let prev = w.frame();
        w.step(3);
        let next = w.frame();
        let vis = l1::see(Mode::Cells, &prev, &next);
        let run = |owner: Vec<i8>, homes: Vec<(i8, usize)>| {
            let mut tr = Tracker::new();
            tr.aim = Some(aim(me, 3));
            tr.step(&vis, &vec![0.0; NP * NP], me, &next, &owner, &homes);
            tr.step(&vis, &vec![0.0; NP * NP], me, &next, &owner, &homes);
            tr.tracks.iter().map(|t| (t.contact, t.contact_moved, t.free)).collect::<Vec<_>>()
        };
        assert_eq!(run(vec![-1; NP * NP], vec![]), run(vec![2; NP * NP], vec![(0, 7), (3, 9)]));
    }
}
