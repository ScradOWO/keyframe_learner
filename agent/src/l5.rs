//! L5: self-set goals, and planning with the learned world model (autotelic, IMGEP-style).
//!
//! Life of one seed: L1 training (random), then the L4 learner (L3c policy, contextual kind model) for 25 worlds,
//! exactly as `l4`'s L4 arm. Then WORLDS goal worlds. In each, the L4 learner first lives one episode (EP_LEN steps)
//! to find tracks; then it sets itself a goal from its own state, and four arms try it from the same state:
//!
//! - Goal space: "move a pushable-kind object to a target cell". Pushable = a live track whose L4 policy kind has
//!   P(move | push, beyond free) > 0.5 and P(move | push, beyond occupied) < 0.5 (Laplace counts, learner state).
//!   Target = a patch 2..=5 (Manhattan) from the object, free in the learner's occupancy estimate, for which its
//!   own planner finds a plan (goals where it believes it can act; objects without such a target are skipped). Both drawn with a fixed goal RNG, before the arms fork, so every arm gets the same goal.
//! - The world is rebuilt per arm by replaying the episode's actions (`Rng` is not `Clone`); the learner state
//!   (tracker, trace, L1 counts, kinds, L4 counts) is cloned. Only the L5 arm's learner state lives on.
//! - Arms, GOAL_STEPS steps each: random actions; greedy (go to the side of the object opposite the target, then
//!   walk into it; fixed action meanings, the object is its only obstacle, no occupancy and no physics); L5 (`plan`
//!   with the learned model, executed by `Exec`); oracle (BFS on ground truth, an upper bound for context only).
//! - L5's model is learned state only: L1's self-motion (`Contingency::motion`), the goal kind's L4 counts, and
//!   the L4 occupancy estimate (minus the object itself), plus cells where its own move or push failed this goal.
//!   A push is allowed only when the model predicts P(move) > 0.5. The executor replans when the observed
//!   (me, object) differs from the plan's prediction. Surprises reach the L4 counts through `l4::Ctx::post`.
//!
//! Pre-registered (written before the verdict seeds were run; dev = seeds 1-3):
//! verdict sets 22-24 and 25-27, run once. Win: L5's goal success rate (pooled over the set's goals) beats both
//! random's and greedy's, on both verdict sets. The oracle is reported, never part of the win.

use crate::l1::{self, Contingency, Mode, NP, carry, see};
use crate::l2::{self, Tracker, patch_owners};
use crate::l3::{aim, argmax, blobs};
use crate::l3b::Kinds;
use crate::l3c::{self, M, MIN_OBS, candidates, own_patches};
use crate::l4::{Ctx, Pre};
use crate::pixel::{ACTIONS, G, Pos, Room, SubWorld, Truth, World, neighbor};
use crate::stats;
use keyframe::model::Rng;
use std::collections::VecDeque;

const WORLDS: u64 = 200; // goal worlds per seed (at most one goal each; most have no goal the learner believes it can reach)
const GOAL_STEPS: usize = 60; // step budget per goal
pub(crate) const SUB_GOAL_STEPS: usize = 120; // L5c subpixel: 1-3 px per step instead of 4, so twice the budget
const PATIENCE: usize = 4; // L5c subpixel: re-issues of a plan step while (me, object) has not reached its predicted patches
const DIST: (usize, usize) = (2, 5); // target distance from the object, patches
const MOTION_MIN: f64 = 0.25; // patches per frame an action's shift must exceed its rate under other actions by
const ARMS: [&str; 4] = ["random", "greedy (no model)", "L5 plan (learned model)", "oracle (ground truth)"];

/// A world the L5 harness runs in: the cell world, or `SubWorld` (L5c `subpixel`).
pub(crate) trait Arena: Room + Sized {
    const SUB: bool;
    const SLIDE: bool = false; // L8 momentum world (src/l8.rs)
    fn make(seed: u64) -> Self;
    /// Ground truth: first action moving block `bi` toward target patch `goal`, or None.
    fn oracle(&self, bi: usize, goal: Pos) -> Option<usize>;
    /// Ground truth: an arm-independent goal (block, target patch); `ws`/`acts` rebuild this world by replay.
    fn fair_goal(&self, gr: &mut Rng, ws: u64, acts: &[usize]) -> Option<(usize, Pos)>;
}

impl Arena for World {
    const SUB: bool = false;
    fn make(seed: u64) -> Self {
        World::new(seed)
    }
    fn oracle(&self, bi: usize, goal: Pos) -> Option<usize> {
        oracle(self, bi, goal)
    }
    fn fair_goal(&self, gr: &mut Rng, _: u64, _: &[usize]) -> Option<(usize, Pos)> {
        crate::l5fair::fair_goal(self, gr)
    }
}

impl Arena for SubWorld {
    const SUB: bool = true;
    fn make(seed: u64) -> Self {
        SubWorld::new(seed)
    }
    fn oracle(&self, bi: usize, goal: Pos) -> Option<usize> {
        crate::l5fair::oracle_sub(&self.t, bi, goal)
    }
    fn fair_goal(&self, gr: &mut Rng, ws: u64, acts: &[usize]) -> Option<(usize, Pos)> {
        crate::l5fair::fair_goal_sub(&self.t, gr, ws, acts)
    }
}

/// The vision a world gets: L1's cell matcher, or L1b's vote matcher in the subpixel world.
pub(crate) fn mode<W: Arena>() -> Mode {
    if W::SUB { Mode::Sub { vote: true, coarse: false } } else { Mode::Cells }
}

pub(crate) fn shift(p: usize, (dx, dy): (isize, isize)) -> Option<usize> {
    let (x, y) = ((p % NP) as isize + dx, (p / NP) as isize + dy);
    (x >= 0 && y >= 0 && x < NP as isize && y < NP as isize).then(|| y as usize * NP + x as usize)
}

fn dist(a: usize, b: usize) -> usize {
    (a % NP).abs_diff(b % NP) + (a / NP).abs_diff(b / NP)
}

/// Laplace rate.
pub(crate) fn rate((n, k): (usize, usize)) -> f32 {
    (k as f32 + 1.0) / (n as f32 + 2.0)
}

/// The learned world model the planner uses.
#[derive(Clone, Debug)]
pub struct Model {
    pub mv: [Option<(isize, isize)>; ACTIONS], // self-motion per action (L1)
    pub p: [f32; 2],                           // P(object moves | push, beyond free / occupied) (L4, object's kind)
    pub roll: [f32; 2],                        // L8: P(it goes on one more patch | next patch free / occupied); 0 = stops after one
}

impl Model {
    pub fn learned(cont: &Contingency, kind: [(usize, usize); 2]) -> Model {
        Model { mv: std::array::from_fn(|a| cont.motion(a, MOTION_MIN)), p: [rate(kind[0]), rate(kind[1])], roll: [0.0; 2] }
    }
}

/// One predicted step: action, then where "me" and the object will be, and whether it is a push.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub a: usize,
    pub me: usize,
    pub obj: usize,
    pub push: bool,
}

/// Shortest action sequence (BFS over (me, object)) that puts the object on `goal`. Learner state only: its self
/// and object estimates, its occupancy estimate (`occ`, object excluded) and its learned model. A move into an
/// occupied patch is predicted to fail and never planned; a push only when the model predicts the object moves.
pub fn plan(me: usize, obj: usize, goal: usize, occ: &[bool], m: &Model) -> Option<Vec<Step>> {
    let n = NP * NP;
    let idx = |me: usize, obj: usize| me * n + obj;
    let mut from: Vec<Option<(usize, Step)>> = vec![None; n * n];
    let start = idx(me, obj);
    let mut seen = vec![false; n * n];
    seen[start] = true;
    let mut q = VecDeque::from([(me, obj)]);
    while let Some((s, o)) = q.pop_front() {
        if o == goal {
            let mut path = Vec::new();
            let mut cur = idx(s, o);
            while let Some((prev, st)) = from[cur] {
                path.push(st);
                cur = prev;
            }
            path.reverse();
            return Some(path);
        }
        for (a, d) in m.mv.iter().enumerate() {
            let Some(d) = *d else { continue };
            let Some(s2) = shift(s, d) else { continue };
            let st = if s2 == o {
                let b = shift(o, d);
                if m.p[b.is_none_or(|b| occ[b]) as usize] <= 0.5 {
                    continue; // the model predicts this push does nothing
                }
                let Some(mut b) = b else { continue };
                while let Some(n) = shift(b, d).filter(|&n| m.roll[occ[n] as usize] > 0.5) {
                    b = n; // L8: it keeps going while the model predicts so
                }
                Step { a, me: o, obj: b, push: true }
            } else if occ[s2] {
                continue;
            } else {
                Step { a, me: s2, obj: o, push: false }
            };
            let k = idx(st.me, st.obj);
            if !seen[k] {
                seen[k] = true;
                from[k] = Some((idx(s, o), st));
                q.push_back((st.me, st.obj));
            }
        }
    }
    None
}

/// Plan execution with replanning on surprise. `blocked`: patches where this goal's own move or push failed.
#[derive(Default)]
pub struct Exec {
    pub plan: VecDeque<Step>,
    pending: Option<(Step, usize, usize)>, // step taken, (me, obj) before it
    pub blocked: Vec<bool>,
    pub plans: usize,      // plans made (first one included)
    pub surprises: usize,  // observed (me, obj) differed from the prediction: replan
    pub push_fails: usize, // of which a predicted push that left the object in place
    pub noplan: usize,     // steps with no plan found
    pub sub: bool,         // L5c subpixel: wait (re-issue the step) while (me, obj) is still on its way
    pub wait: usize,       // re-issues of the pending step so far
}

impl Exec {
    /// Next action from the observed (me, obj), or None if no plan exists.
    pub fn act(&mut self, me: usize, obj: usize, goal: usize, occ: &[bool], m: &Model) -> Option<usize> {
        if self.blocked.is_empty() {
            self.blocked = vec![false; NP * NP];
        }
        if self.will_wait(me, obj) {
            self.wait += 1;
            return self.pending.map(|p| p.0.a);
        }
        self.wait = 0;
        if let Some((s, me0, obj0)) = self.pending.take() {
            if (me, obj) != (s.me, s.obj) {
                self.surprises += 1;
                self.plan.clear();
                if s.push && obj == obj0 {
                    self.push_fails += 1;
                    self.blocked[s.obj] = true; // pushed and it did not move: something is beyond
                } else if !s.push && me == me0 {
                    self.blocked[s.me] = true; // my move did not move me: something is there
                }
            }
        }
        if self.plan.is_empty() {
            let occ: Vec<bool> = (0..NP * NP).map(|p| p != obj && (occ[p] || self.blocked[p])).collect();
            self.plans += 1;
            match plan(me, obj, goal, &occ, m) {
                Some(p) => self.plan = p.into(),
                None => {
                    self.noplan += 1;
                    return None;
                }
            }
        }
        let s = self.plan.pop_front()?;
        self.pending = Some((s, me, obj));
        Some(s.a)
    }
    /// Subpixel only: me and the object are each where they were or where the step predicts, not both arrived
    /// yet, and patience is left. A 1-3 px step needs several actions to change patches.
    pub fn will_wait(&self, me: usize, obj: usize) -> bool {
        self.sub && self.wait < PATIENCE && self.pending.is_some_and(|(s, me0, obj0)| (me == me0 || me == s.me) && (obj == obj0 || obj == s.obj) && (me, obj) != (s.me, s.obj))
    }
}

/// Greedy, no world model: fixed action meanings; go around the object (its only obstacle) to the side opposite
/// the target, then walk into it.
pub fn greedy(me: usize, obj: usize, goal: usize) -> usize {
    let (dx, dy) = ((goal % NP) as isize - (obj % NP) as isize, (goal / NP) as isize - (obj / NP) as isize);
    let (a, d) = if dx.abs() >= dy.abs() { if dx > 0 { (3, (1, 0)) } else { (2, (-1, 0)) } } else if dy > 0 { (1, (0, 1)) } else { (0, (0, -1)) };
    match shift(obj, (-d.0, -d.1)) {
        Some(stand) if stand != me => {
            let mut occ = vec![false; NP * NP];
            occ[obj] = true;
            l3c::step(me, &[stand], &occ)
        }
        _ => a,
    }
}

/// Oracle: BFS on the true world (cells; walls, items and other blocks are solid; distractors are not, as in
/// `World::step`). First action, or None if the goal block cannot reach `goal`.
pub(crate) fn oracle(w: &World, bi: usize, goal: Pos) -> Option<usize> {
    let wall = |(x, y): Pos| x == 0 || y == 0 || x == G - 1 || y == G - 1;
    let solid = |p: Pos| wall(p) || w.items.contains(&p) || w.blocks.iter().enumerate().any(|(j, &b)| j != bi && b == p);
    let id = |(x, y): Pos| y * G + x;
    let mut first: Vec<Option<usize>> = vec![None; G * G * G * G];
    let start = (w.body, w.blocks[bi]);
    if start.1 == goal {
        return None;
    }
    let mut seen = vec![false; G * G * G * G];
    seen[id(start.0) * G * G + id(start.1)] = true;
    let mut q = VecDeque::from([start]);
    while let Some((b, o)) = q.pop_front() {
        for a in 0..4 {
            let nb = neighbor(b, a);
            let st = if nb == o {
                let mut no = neighbor(o, a);
                if solid(no) { continue }
                while w.slide && !solid(neighbor(no, a)) {
                    no = neighbor(no, a);
                }
                (nb, no)
            } else if solid(nb) {
                continue;
            } else {
                (nb, o)
            };
            let k = id(st.0) * G * G + id(st.1);
            if seen[k] {
                continue;
            }
            seen[k] = true;
            first[k] = Some(first[id(b) * G * G + id(o)].unwrap_or(a));
            if st.1 == goal {
                return first[k];
            }
            q.push_back(st);
        }
    }
    None
}

/// The learner's state that the arms clone.
#[derive(Clone)]
pub(crate) struct Mind {
    pub prev: Vec<f32>,
    pub trace: Vec<f32>,
    pub tr: Tracker,
    pub cont: Contingency,
    pub km: Kinds,
    pub cx: Ctx,
    pub look: crate::percept::Look, // arm 5 (L5c + perception v2): this episode's learned self appearance
}

pub(crate) struct Goal {
    pub track: Option<usize>, // None (l5fair): the arm adopts the learner's track on `obj` when it has one
    pub kind: Option<usize>,  // None: the arm assigns the track's kind once it can
    pub obj: usize,           // object patch at goal time
    pub goal: usize,          // target patch
    pub id: i8,               // ground truth: the true object at `obj` (scoring only)
}

#[derive(Default, Clone, Debug, PartialEq)]
pub(crate) struct Out {
    pub goals: usize,
    pub success: usize,
    pub steps: usize, // summed over successes
    pub pushes_pred: usize,
    pub pushes_wrong: usize, // predicted pushes after which the goal object did not truly move
    plans: usize,
    pub surprises: usize,
    push_fails: usize,
    noplan: usize,
    pub hits: usize,
    pub frames: usize,
    first_plan: usize, // goals where L5's first plan existed
    solvable: usize,   // ground truth: goals the oracle can solve at goal time (a true block, a true path)
    solved: usize,     // successes on those
    // L5 arm diagnostics for l5fair (per goal, not summed by `add`):
    pub start: u8, // no plan at step 0: 1 no track on the object, 2 kind not learned pushable, 3 other
    pub ev: Option<[bool; 4]>, // first failed prediction / no-plan / believed-done event: [self wrong, object estimate on a distractor, distractor within 1 cell of body or object, object estimate wrong]
    pub upush: [usize; 2], // L5c arm (src/l5c.rs): optimistic pushes of the unknown-kind object, of which it moved
    pub used: usize,       // steps taken
    pub rejected: bool,    // arm 6 (src/l6b.rs): gave up on this object (no plan at start, or its first push failed)
}

impl Out {
    fn add(&mut self, o: &Out) {
        let f = [&mut self.goals, &mut self.success, &mut self.steps, &mut self.pushes_pred, &mut self.pushes_wrong, &mut self.plans, &mut self.surprises, &mut self.push_fails, &mut self.noplan, &mut self.hits, &mut self.frames, &mut self.first_plan, &mut self.solvable, &mut self.solved];
        let g = [o.goals, o.success, o.steps, o.pushes_pred, o.pushes_wrong, o.plans, o.surprises, o.push_fails, o.noplan, o.hits, o.frames, o.first_plan, o.solvable, o.solved];
        f.into_iter().zip(g).for_each(|(a, b)| *a += b);
    }
}

/// Where the goal track is now: the predicted / last patch if it still holds it, else its nearest patch.
fn observe(tr: &Tracker, track: usize, last: usize, pred: Option<usize>) -> usize {
    let f: Vec<usize> = (0..NP * NP).filter(|&p| tr.labels[p] == Some(track)).collect();
    if let Some(p) = pred.filter(|p| f.contains(p)) {
        return p;
    }
    if f.contains(&last) || f.is_empty() {
        return last;
    }
    *f.iter().min_by_key(|&&p| dist(p, last)).unwrap()
}

fn true_cell(t: &Truth, id: i8) -> Option<Pos> {
    let (nb, nd) = (t.blocks.len() as i8, t.distractors.len() as i8);
    let p = match id {
        i if i < 1 => return None,
        i if i <= nb => t.blocks[i as usize - 1],
        i if i <= nb + nd => t.distractors[(i - nb - 1) as usize],
        i => t.items[(i - nb - nd - 1) as usize],
    };
    Some(Truth::home(p))
}

pub(crate) fn replay<W: Arena>(ws: u64, acts: &[usize]) -> W {
    let mut w = W::make(ws);
    w.frame();
    for &a in acts {
        w.step(a);
        w.frame();
    }
    w
}

/// One arm on one goal. Perception and learning are the same in every arm (L1 trace, L2b tracker, L3c kinds,
/// L4 counts); only the action choice differs. Arm 4 is L5c (src/l5c.rs): L5 plus still blobs as unknown-kind objects.
/// Arm 5 is L5c with perception v2 (src/percept.rs): "me" from trace + learned self look, still objects by color segments.
/// Arm 6 is L5c that tries before committing (src/l6b.rs): it gives up on the object (`Out::rejected`) when no plan
/// exists at the start, or when its first push leaves the object in place; after one push that moved it, it is L5c.
pub(crate) fn run_arm<W: Arena>(arm: usize, w: &mut W, mind: &mut Mind, g: &Goal, r: &mut Rng) -> Out {
    run_arm_for(arm, w, mind, g, r, if W::SUB { SUB_GOAL_STEPS } else { GOAL_STEPS })
}

/// `run_arm` with a step budget.
pub(crate) fn run_arm_for<W: Arena>(arm: usize, w: &mut W, mind: &mut Mind, g: &Goal, r: &mut Rng, budget: usize) -> Out {
    let mut o = Out { goals: 1, ..Default::default() };
    let mut ex = Exec { sub: W::SUB, ..Default::default() };
    let (mut obj, mut pred) = (g.obj, None::<usize>);
    let gcell = (g.goal % NP, g.goal / NP);
    let bi = (g.id >= 1 && (g.id as usize) <= w.truth().blocks.len()).then(|| g.id as usize - 1);
    o.solvable = bi.is_some_and(|bi| w.oracle(bi, gcell).is_some()) as usize;
    let (mut track, mut kind, mut last_flags) = (g.track, g.kind, [false; 4]);
    let (mut unk, mut still) = (crate::l5c::Unknown::new(&mind.cx), false); // L5c only
    unk.bold = W::SLIDE;
    let mut committed = false; // arm 6: a push of this object has moved it
    let mut slid = None::<(usize, usize)>; // arm 7: (object patch before, predicted patch after) of the last planned push
    for step in 0..budget {
        o.used = step;
        let me = if arm == 5 { mind.look.me(&mind.trace, &mind.prev) } else { argmax(&mind.trace) };
        let t0 = w.truth();
        let own0 = patch_owners(&t0);
        let own = own_patches(me, &mind.tr);
        let bl = blobs(&mind.prev);
        let (_, of) = candidates(me, &mind.tr, &bl, &own, &mut mind.km, true);
        let pre = Pre::new(me, &mind.prev, &mind.tr);
        if track.is_none() {
            // l5fair: the learner's track on the object's patch at goal time, or later one just born next to it
            // that moved away from it (the object was untracked until it moved)
            let born = |d: (isize, isize)| {
                let q = shift(obj, d)?;
                mind.tr.labels[q].filter(|&t| !own[q] && mind.tr.tracks[t].frames <= 1 && (mind.tr.tracks[t].v.0.signum(), mind.tr.tracks[t].v.1.signum()) == d)
            };
            track = mind.tr.labels[obj].filter(|_| step == 0 && !own[obj]).or_else(|| [(0, -1), (0, 1), (-1, 0), (1, 0)].into_iter().find_map(born));
            if arm >= 4 && track.is_none() {
                // L5c: a track just born on the patch where I believe I pushed the still object
                track = mind.tr.labels[obj].filter(|&t| !own[obj] && mind.tr.tracks[t].frames <= 1);
            }
        }
        if kind.is_none() {
            kind = track.and_then(|t| mind.km.assign(&mind.tr.tracks[t]));
        }
        if let Some(t) = track {
            obj = observe(&mind.tr, t, obj, pred);
        }
        if arm >= 4 {
            let seg = if arm == 5 { crate::percept::still_object } else { crate::l5c::still_object };
            still |= step == 0 && track.is_none() && seg(obj, &own, &mind.tr, &mind.prev);
            unk.patient = ex.will_wait(me, obj);
            if let Some(p) = unk.resolve(obj, track.is_some(), &crate::l3::salient(&mind.prev)) {
                obj = p; // it moved, untracked so far: it is where the push put it
            }
        }
        if let Some((o0, p)) = slid.take().filter(|_| arm == 7) {
            if obj == o0 && crate::l3::salient(&mind.prev)[p] {
                obj = p; // L8: the object is not followed (it jumped), but something now shows where it was predicted to stop
            }
        }
        let mut push_pred = false;
        let a = match arm {
            0 => r.below(ACTIONS),
            1 => greedy(me, obj, g.goal),
            2 | 4 | 5 | 6 | 7 => {
                let known = kind.and_then(|k| mind.cx.pk.get(k).copied());
                // L5c: no kind with free-push evidence yet -> unknown kind, optimistic push model (src/l5c.rs)
                // subpixel: kinds are unreliable there (L2b ARI ~0.5), so the object's own pushes decide, from the pooled prior
                let unknown = arm >= 4 && (track.is_some() || still) && (W::SUB || known.is_none_or(|k| k[0].0 == 0));
                let mut m = if unknown { Model { p: unk.p(), ..Model::learned(&mind.cont, [(0, 0); 2]) } } else { Model::learned(&mind.cont, known.unwrap_or([(0, 0); 2])) };
                if arm == 7 {
                    m.roll = mind.cx.roll[track.is_some() as usize].map(rate); // L8 (src/l8.rs): L5c plus the learned "keeps going" rates
                }
                // subpixel L5c: my body straddles up to 4 patches, so patches next to "me" are not obstacles (failed moves still mark them)
                let mine = |p: usize| arm >= 4 && W::SUB && (p % NP).abs_diff(me % NP) <= 1 && (p / NP).abs_diff(me / NP) <= 1;
                // arm 6: the instructed target is taken to be free, and inside the ring only patches a thing fills are occupied
                let filled_occ = arm == 6 || (W::SLIDE && arm >= 4); // L8 momentum world: L5c and L8 use L6b's occupancy too
                let fill = if filled_occ { crate::l6b::filled(&mind.prev, &own) } else { Vec::new() };
                let occ6 = |p: usize| p != g.goal && (crate::percept::ring(p) || fill[p]);
                let occ: Vec<bool> = (0..NP * NP).map(|p| pre.occ[p] && !mine(p) && track.is_none_or(|t| mind.tr.labels[p] != Some(t)) && (!filled_occ || occ6(p))).collect();
                let (s0, pf0, was_push) = (ex.surprises, ex.push_fails, ex.pending.is_some_and(|p| p.0.push));
                let a = ex.act(me, obj, g.goal, &occ, &m);
                if arm == 6 && !committed {
                    if (step == 0 && a.is_none()) || ex.push_fails > pf0 {
                        o.rejected = true;
                        break;
                    }
                    committed = was_push;
                }
                if let Some((s, _, _)) = ex.pending.filter(|p| unknown && a.is_some() && p.0.push && ex.wait == 0) {
                    unk.attempt(obj, s.obj, (occ[s.obj] || ex.blocked[s.obj]) as usize);
                }
                slid = ex.pending.filter(|p| a.is_some() && p.0.push).map(|p| (obj, p.0.obj));
                // ---- failure diagnostics (ground truth, scoring only) ----
                let at = |p: Pos| p.1 * NP + p.0;
                let (body, tobj) = (Truth::home(t0.body), true_cell(&t0, g.id));
                let dis: Vec<Pos> = t0.distractors.iter().map(|&d| Truth::home(d)).collect();
                let near = |q: Pos| dis.iter().any(|d| d.0.abs_diff(q.0) <= 1 && d.1.abs_diff(q.1) <= 1);
                let flags = [me != at(body), dis.iter().any(|&d| at(d) == obj), near(body) || tobj.is_some_and(near), tobj.map(at) != Some(obj)];
                if step == 0 && a.is_none() {
                    o.start = if track.is_none() && !still { 1 } else if m.p[0] <= 0.5 { 2 } else { 3 };
                } else if o.ev.is_none() && o.start == 0 && (ex.surprises > s0 || a.is_none()) {
                    o.ev = Some(std::array::from_fn(|i| flags[i] || last_flags[i])); // the failed step and the one before it
                }
                last_flags = flags;
                if step == 0 && a.is_some() {
                    o.first_plan += 1;
                }
                pred = ex.pending.map(|p| p.0.obj);
                push_pred = ex.pending.is_some_and(|p| p.0.push) && a.is_some();
                a.unwrap_or_else(|| r.below(4))
            }
            _ => bi.and_then(|bi| w.oracle(bi, gcell)).unwrap_or_else(|| r.below(4)),
        };
        // ---- act and perceive (as in l3c::episode) ----
        mind.tr.aim = Some(aim(me, a));
        let pushed = w.step(a);
        o.used = step + 1;
        let next = w.frame();
        let vis = see(mode::<W>(), &mind.prev, &next);
        let pmi: Vec<f32> = vis.sym.iter().map(|&f| mind.cont.pmi(a, f)).collect();
        let new_trace = carry(&mind.trace, &vis.d, &pmi);
        mind.cont.learn(a, &vis.sym);
        if arm == 5 {
            mind.look.update(&new_trace, &next);
        }
        let before: Vec<(usize, usize)> = of.iter().map(|&(i, _)| (mind.tr.tracks[i].contact, mind.tr.tracks[i].contact_moved)).collect();
        let t1 = w.truth();
        mind.tr.step(&vis, &new_trace, me, &next, &patch_owners(&t1), &l2::homes(&t1));
        mind.km.learn(&of, &before, &mind.tr.tracks);
        mind.cx.post(&pre, me, a, &vis, &mut mind.tr, &of, &[], &own0, &t0, &t1, &next);
        // ---- scoring (ground truth) ----
        if push_pred {
            o.pushes_pred += 1;
            o.pushes_wrong += (bi.is_none() || pushed != bi) as usize;
        }
        if a != crate::pixel::NOOP {
            o.frames += 1;
            let (h, s) = (Truth::home(t1.body), if arm == 5 { mind.look.me(&new_trace, &next) } else { argmax(&new_trace) });
            o.hits += ((s % NP).abs_diff(h.0) <= 1 && (s / NP).abs_diff(h.1) <= 1) as usize;
        }
        (mind.trace, mind.prev) = (new_trace, next);
        if true_cell(&t1, g.id) == Some(gcell) {
            (o.success, o.steps, o.solved) = (1, step + 1, o.solvable);
            break;
        }
    }
    (o.plans, o.surprises, o.push_fails, o.noplan) = (ex.plans, ex.surprises, ex.push_fails, ex.noplan);
    o.upush = [unk.tries, unk.moved];
    o
}

struct SeedOut {
    arms: Vec<Out>,
    worlds: usize,
    is_block: usize,
    motion: String,
    pk: String,
}

fn seed_run(seed: u64) -> SeedOut {
    let (mut cont, _) = l1::train(seed, Mode::Cells);
    let mut r = Rng::new(seed ^ 0x0013_A3F0); // same action RNG and worlds as L3c / L4
    let (mut km, mut m, mut cx) = (Kinds::default(), M::default(), Ctx { contextual: true, ..Default::default() });
    for ep in 0..25u64 {
        l3c::episode(World::new(2_000_000 + seed * 1000 + ep), 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
    }
    let mut gr = Rng::new(seed ^ 0x0015_60A1); // goal sampling
    let mut out = SeedOut { arms: vec![Out::default(); ARMS.len()], worlds: 0, is_block: 0, motion: String::new(), pk: String::new() };
    for ep in 0..WORLDS {
        let ws = 3_000_000 + seed * 1000 + ep;
        let mut w = World::new(ws);
        let (mut tr, trace, prev, acts) = l3c::episode_in(&mut w, 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
        out.worlds += 1;
        // ---- goal, from learner state only ----
        let me = argmax(&trace);
        let own = own_patches(me, &tr);
        let pushable = |k: [(usize, usize); 2]| rate(k[0]) > 0.5 && rate(k[1]) < 0.5;
        let mut objs = Vec::new();
        for i in 0..tr.tracks.len() {
            let f: Vec<usize> = (0..NP * NP).filter(|&p| tr.labels[p] == Some(i)).collect();
            let t = &tr.tracks[i];
            if t.dead || t.missed > 0 || t.frames < MIN_OBS || f.is_empty() || f.iter().any(|&p| own[p]) {
                continue;
            }
            // a pushable-kind track that I have seen move when I pushed it with free space beyond (L4 counts)
            if t.dctx[0].1 == 0 {
                continue;
            }
            if let Some(j) = km.assign(t) {
                if cx.pk.get(j).is_some_and(|&k| pushable(k)) {
                    objs.push((i, j, f[0]));
                }
            }
        }
        if objs.is_empty() {
            continue;
        }
        // reachable = my own model finds a plan for it (IMGEP: goals sampled where I believe I can act)
        let occ0 = crate::l4::occupancy(&prev, &tr, &own);
        let feasible: Vec<((usize, usize, usize), Vec<usize>)> = objs
            .into_iter()
            .map(|(i, j, obj)| {
                let occ: Vec<bool> = occ0.iter().zip(&tr.labels).map(|(&o, &l)| o && l != Some(i)).collect();
                let m = Model::learned(&cont, cx.pk[j]);
                let tg = (0..NP * NP).filter(|&p| (DIST.0..=DIST.1).contains(&dist(p, obj)) && !occ[p] && plan(me, obj, p, &occ, &m).is_some()).collect();
                ((i, j, obj), tg)
            })
            .filter(|x: &(_, Vec<usize>)| !x.1.is_empty())
            .collect();
        if feasible.is_empty() {
            continue;
        }
        let ((track, kind, obj), tg) = &feasible[gr.below(feasible.len())];
        let (track, kind, obj, goal) = (*track, *kind, *obj, tg[gr.below(tg.len())]);
        let id = patch_owners(&w.truth())[obj];
        let g = Goal { track: Some(track), kind: Some(kind), obj, goal, id };
        out.is_block += (id >= 1 && (id as usize) <= w.blocks.len()) as usize;
        // ---- the arms, from the same world and learner state ----
        tr.aim = None;
        let base = Mind { prev, trace, tr, cont: cont.clone(), km: km.clone(), cx: cx.clone(), look: Default::default() };
        for (arm, acc) in out.arms.iter_mut().enumerate() {
            let mut w2: World = replay(ws, &acts);
            assert_eq!(w2.truth(), w.truth(), "replay rebuilds the world");
            let mut mind = base.clone();
            let mut ar = Rng::new(seed * 7_777 + ep * 31 + 5);
            acc.add(&run_arm(arm, &mut w2, &mut mind, &g, &mut ar));
            if arm == 2 {
                (cont, km, cx) = (mind.cont, mind.km, mind.cx); // the L5 learner lives on
            }
        }
    }
    out.motion = (0..ACTIONS).map(|a| format!("{a}:{:?}", cont.motion(a, MOTION_MIN))).collect::<Vec<_>>().join(" ");
    out.pk = cx.pk.iter().map(|k| format!("{:.2}/{:.2}({}/{})", rate(k[0]), rate(k[1]), k[0].0, k[1].0)).collect::<Vec<_>>().join(" ");
    out
}

fn pct(a: usize, b: usize) -> f32 {
    100.0 * a as f32 / b.max(1) as f32
}

fn table(seeds: &[u64], rs: &[SeedOut]) -> Vec<f32> {
    let goals: usize = rs.iter().map(|s| s.arms[0].goals).sum();
    println!(
        "\nseeds {seeds:?}: {goals} goals in {} worlds; goal object truly a block: {}/{goals}; L5 first plan found: {}/{goals}",
        rs.iter().map(|s| s.worlds).sum::<usize>(),
        rs.iter().map(|s| s.is_block).sum::<usize>(),
        rs.iter().map(|s| s.arms[2].first_plan).sum::<usize>()
    );
    println!("| arm | success (pooled) | success per seed, mean [min,max] | success on oracle-solvable goals | steps to success | predicted pushes | wrong push predictions | surprises (replans) / goal | failed pushes / goal | no-plan steps | self-loc |\n|---|---|---|---|---|---|---|---|---|---|---|");
    let mut pooled = Vec::new();
    for (i, name) in ARMS.iter().enumerate() {
        let mut t = Out::default();
        rs.iter().for_each(|s| t.add(&s.arms[i]));
        pooled.push(pct(t.success, t.goals));
        let per = stats(&rs.iter().map(|s| pct(s.arms[i].success, s.arms[i].goals)).collect::<Vec<_>>());
        let l5 = |s: String| if i == 2 { s } else { "n/a".into() };
        println!(
            "| {name} | {}/{} = {:.1}% | {per} | {}/{} = {:.1}% | {:.1} | {} | {} | {} | {} | {} | {:.1}% |",
            t.success,
            t.goals,
            pct(t.success, t.goals),
            t.solved,
            t.solvable,
            pct(t.solved, t.solvable),
            t.steps as f32 / t.success.max(1) as f32,
            l5(t.pushes_pred.to_string()),
            l5(format!("{} = {:.1}%", t.pushes_wrong, pct(t.pushes_wrong, t.pushes_pred))),
            l5(format!("{:.2}", t.surprises as f32 / t.goals.max(1) as f32)),
            l5(format!("{:.2}", t.push_fails as f32 / t.goals.max(1) as f32)),
            l5(format!("{:.1}%", pct(t.noplan, GOAL_STEPS * t.goals))),
            pct(t.hits, t.frames),
        );
    }
    for (s, o) in seeds.iter().zip(rs) {
        println!("seed {s}: learned self-motion {}; L4 policy kinds P(move|free)/P(move|occ)(n free/n occ): {}", o.motion, o.pk);
    }
    pooled
}

/// `new`: the verdict sets 22-24 and 25-27, run once. Otherwise the dev set 1-3.
pub fn main(new: bool) {
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![22, 23, 24], vec![25, 26, 27]] } else { vec![vec![1, 2, 3]] };
    println!("L5, cells: self-set goals (move a pushable-kind object 2-5 patches), {GOAL_STEPS} steps per goal; L1 training, 25 L4 worlds, then {WORLDS} goal worlds per seed (1 L4 episode, then the goal).");
    let all: Vec<Vec<SeedOut>> = sets.iter().map(|s| std::thread::scope(|sc| s.iter().map(|&x| sc.spawn(move || seed_run(x))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect())).collect();
    let pooled: Vec<Vec<f32>> = sets.iter().zip(&all).map(|(s, rs)| table(s, rs)).collect();
    for (s, p) in sets.iter().zip(&pooled) {
        println!("seeds {s:?}: oracle gap (oracle - L5) {:.1} points", p[3] - p[2]);
    }
    if new {
        // Pre-registered (module doc): L5 pooled success > random and > greedy on both verdict sets.
        let win = pooled.iter().all(|p| p[2] > p[0] && p[2] > p[1]);
        println!("\nverdict: L5 vs random vs greedy per set: {}; L5 WINS: {win}", pooled.iter().map(|p| format!("{:.1}% vs {:.1}% vs {:.1}%", p[2], p[0], p[1])).collect::<Vec<_>>().join(", "));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;

    const RIGHT: usize = 3;

    fn hand_model(p: [f32; 2]) -> Model {
        Model { mv: [Some((0, -1)), Some((0, 1)), Some((-1, 0)), Some((1, 0)), None], p, roll: [0.0; 2] }
    }

    /// Replays a plan in a tiny scripted world with the true push rule: the object moves unless the patch beyond
    /// is occupied.
    fn simulate(me: usize, obj: usize, occ: &[bool], m: &Model, p: &[Step]) -> (usize, usize) {
        p.iter().fold((me, obj), |(s, o), st| {
            let d = m.mv[st.a].unwrap();
            let s2 = shift(s, d).unwrap();
            assert!(!occ[s2] || s2 == o, "walked into an obstacle");
            if s2 == o {
                let b = shift(o, d).unwrap();
                if occ[b] { (s, o) } else { (o, b) }
            } else {
                (s2, o)
            }
        })
    }

    #[test]
    fn plans_a_scripted_push_puzzle_with_a_hand_set_model() {
        // me at (2,5), object at (5,5), goal (5,3): walk around an obstacle at (4,6) to get under the object,
        // then push it up twice. An obstacle right of the object makes any goal past it unreachable.
        let at = |x: usize, y: usize| y * NP + x;
        let mut occ = vec![false; NP * NP];
        for y in 0..NP {
            occ[at(0, y)] = true;
            occ[at(NP - 1, y)] = true;
        }
        for y in 0..NP {
            occ[at(6, y)] = true; // a wall right of the object
        }
        occ[at(4, 6)] = true;
        let m = hand_model([0.9, 0.05]);
        let (me, obj, goal) = (at(2, 5), at(5, 5), at(5, 3));
        let p = plan(me, obj, goal, &occ, &m).expect("solvable");
        assert_eq!(simulate(me, obj, &occ, &m, &p).1, goal);
        assert_eq!(p.last().unwrap().obj, goal);
        assert_eq!(p.iter().filter(|s| s.push).count(), 2, "two pushes up");
        assert!(p.iter().all(|s| !occ[s.me]), "never walks into an obstacle");
        assert!(plan(at(4, 5), obj, at(7, 5), &occ, &m).is_none(), "the object cannot pass the wall at x = 6");
    }

    #[test]
    fn refuses_pushes_the_model_predicts_are_blocked() {
        let at = |x: usize, y: usize| y * NP + x;
        let mut occ = vec![false; NP * NP];
        occ[at(7, 5)] = true; // something right behind the object
        let (me, obj) = (at(5, 5), at(6, 5));
        // goal one patch right, behind the obstacle: only reachable by pushing into occupied space
        let only_way = at(7, 5);
        let m = hand_model([0.9, 0.05]);
        assert!(plan(me, obj, only_way, &occ, &m).is_none(), "push into occupied space is never planned");
        // a model that believes occupied space does not matter would plan it
        let naive = hand_model([0.9, 0.9]);
        let p = plan(me, obj, only_way, &occ, &naive).unwrap();
        assert_eq!((p.len(), p[0].a, p[0].push), (1, RIGHT, true));
        // and a kind that never moves (a static item) is never pushed at all
        let stat = hand_model([0.1, 0.05]);
        assert!(plan(me, obj, at(8, 8), &vec![false; NP * NP], &stat).is_none());
        // no plan ever walks into an occupied patch
        let free_goal = at(6, 2);
        let p = plan(me, obj, free_goal, &occ, &m).unwrap();
        assert!(p.iter().all(|s| !occ[s.me]));
    }

    #[test]
    fn replans_after_a_failed_prediction() {
        let at = |x: usize, y: usize| y * NP + x;
        let occ = vec![false; NP * NP];
        let m = hand_model([0.9, 0.05]);
        let (me, obj, goal) = (at(5, 5), at(6, 5), at(8, 5));
        let mut ex = Exec::default();
        assert_eq!(ex.act(me, obj, goal, &occ, &m), Some(RIGHT));
        assert_eq!((ex.plans, ex.surprises), (1, 0));
        // as predicted: no replan
        assert_eq!(ex.act(obj, at(7, 5), goal, &occ, &m), Some(RIGHT));
        assert_eq!((ex.plans, ex.surprises), (1, 0));
        // the push fails: the object stays at (7,5), I stay at (6,5) -> surprise, the beyond patch is marked, replan
        let a = ex.act(at(6, 5), at(7, 5), goal, &occ, &m);
        assert_eq!((ex.plans, ex.surprises, ex.push_fails), (2, 1, 1));
        assert!(ex.blocked[at(8, 5)]);
        // the goal sits on the now-blocked patch: no plan, no blind push
        assert_eq!(a, None);
        assert_eq!(ex.noplan, 1);
        // a failed plain move marks the patch walked into
        let mut ex = Exec::default();
        let a = ex.act(at(2, 2), at(6, 5), goal, &occ, &m).unwrap();
        let tgt = ex.pending.unwrap().0.me;
        ex.act(at(2, 2), at(6, 5), goal, &occ, &m);
        assert!(ex.blocked[tgt] && ex.surprises == 1 && ex.plans == 2, "move {a} into {tgt} failed");
    }

    #[test]
    fn planner_uses_learner_state_only() {
        // Structural: `plan`, `Exec::act` and `Model::learned` take no `World`/`Truth`. Behavioral: the model
        // built from learner state is unchanged when ground-truth fields of the tracker change.
        use crate::l2::Track;
        use crate::pixel::N_OBJECTS;
        let mut cont = Contingency::new(l1::NF);
        // action 3 moves one patch right (flow symbol for (1,0) = 5), others nothing
        for _ in 0..50 {
            let mut f = vec![l1::STILL; NP * NP];
            f[0] = 5;
            cont.learn(3, &f);
            (0..ACTIONS).filter(|&a| a != 3).for_each(|a| cont.learn(a, &vec![l1::STILL; NP * NP]));
        }
        let m = Model::learned(&cont, [(20, 18), (10, 0)]);
        assert_eq!(m.mv[3], Some((1, 0)));
        assert_eq!(m.mv[4], None);
        assert!(m.p[0] > 0.8 && m.p[1] < 0.1);
        let me = 5 * NP + 5;
        let mut tr = Tracker::new();
        tr.labels[me] = Some(0);
        tr.labels[me + 1] = Some(1);
        tr.tracks.push(Track { frames: 50, owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        tr.tracks.push(Track { frames: 50, owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        let frame = vec![0.5f32; crate::pixel::FRAME];
        let view = |tr: &Tracker| {
            let pre = Pre::new(me, &frame, tr);
            let obj = observe(tr, 1, me + 1, None);
            (obj, plan(me, obj, me + 3, &pre.occ, &m))
        };
        let before = view(&tr);
        assert_eq!(before.0, me + 1);
        assert_eq!(before.1.as_ref().map(|p| p.len()), Some(2));
        tr.tracks[1].owner[2] = 9; // ground-truth fields of the tracker
        tr.cover.push((3, Some(1)));
        assert_eq!(view(&tr), before);
    }

    #[test]
    fn oracle_and_greedy_on_a_small_room() {
        let mut w = World::new(1);
        w.items.clear();
        w.distractors.clear();
        w.body = (3, 5);
        w.blocks = vec![(5, 5), (9, 9), (10, 10)];
        assert_eq!(oracle(&w, 0, (7, 5)), Some(RIGHT));
        let at = |x: usize, y: usize| y * NP + x;
        assert_eq!(greedy(at(4, 5), at(5, 5), at(7, 5)), RIGHT, "behind the object: push");
        let a = greedy(at(6, 5), at(5, 5), at(7, 5));
        assert!(a == 0 || a == 1, "in front of the object: go around it, got {a}");
    }
}
