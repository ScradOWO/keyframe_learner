//! L6: words for things. A teacher speaks words while the agent lives; the agent binds each word to one of its
//! OWN kinds by co-occurrence, then follows spoken instructions with the L5c planner. Cell world.
//!
//! Life per seed: as `l5fair` (L1 training, 25 L4 worlds, then WORLDS goal worlds, one L4 episode before each goal).
//! The teacher speaks only during the 25 L4 worlds. It never changes what the agent does (speech is passive), so
//! the agent's life is the l5fair life step for step, and the teachers (ε = 0, 0.1) are paired: the same moments,
//! the same voices, only the word differs.
//!
//! - Teacher (ground truth, its job): after each step, the referent is the true object the body walked into, else
//!   the nearest true object touching the body (8-neighbourhood), else the body itself if it moved. Types: body
//!   "me", block "box", distractor "bug", static item "rock". It speaks with probability P_SAY; with probability ε
//!   it says one of the other three words instead (uniform). Each utterance is a clip of a random TRAINING voice.
//! - Speech: espeak-ng, 8 accents x 38 speakers; speakers with index % 4 == 3 (9 of 38, all accents: 72 voices)
//!   are held out for instructions and the recognition test. Clips -> `keyframe::audio::features` (32x24 log-mel).
//!   `keyframe::audio`'s `synth` and `mel_bank` are private and the parent crate is off-limits, so both are
//!   copied here verbatim (same voices, rate, window, filters).
//! - Word recognition: a keyframe `Model` (default config) learns each heard clip with the teacher's utterance index
//!   as label: a per-seed random word ID, so "word 2" is just the third word type. The agent never gets ID -> kind.
//! - Agent kinds (learner state only): what it attends at that step (`attend`): the thing in the patch it walked
//!   into, else a thing in its 8-neighbourhood, else itself if it acted. Its kind of that thing (`category`), as in
//!   L4's measurement buckets plus self: SELF; STILL (untracked salient blob, never seen moving); YOUNG (track
//!   younger than MIN_OBS or matching no kind); KIND j (L3c kind memory, j < 8). 11 categories.
//! - Grounding: counts n(word ID, category) over utterances. Meaning(word) = argmax over categories with
//!   n(w, c) > 0 of the Laplace-smoothed PMI (alpha 1 on every cell of the words x categories table), which damps
//!   PMI's bias toward rare categories. Scoring (ground truth): a binding is right when the category's majority
//!   referent type, over every teaching step of the life, is the word's type.
//! - Instructions: goals sampled by ground truth with no arm (half "box": a true block and an oracle-reachable
//!   target cell 2-5 away, as `l5fair::fair_goal`; half "me": a cell 2-5 from the body reachable on free cells).
//!   The instruction is the word spoken by a random held-out voice plus the target cell index. Arms, one learner
//!   snapshot each, GOAL_STEPS steps:
//!   spoken (ε = 0 / 0.1): recognize -> word ID -> bound category; given kind: the category the agent would bind
//!   with an exhaustive noise-free teacher (Laplace-PMI on every attended step's true type; the upper bound for
//!   this agent); random kind: a uniform category among those the agent has attended.
//!   With a category: SELF walks the body to the target (BFS on its occupancy estimate); any other picks the
//!   thing of that category nearest the target (tracks of it; STILL: still blobs; if none, and the category is pushable or has
//!   no push evidence yet, a still blob as an unknown-kind object, L5c's rule) and runs the L5c arm on it.
//!   Success = the instructed thing reaches the target, credited only when the arm acted on a thing of the
//!   instructed type (so an incidental pass is never counted, for every arm alike).
//!
//! Pre-registered (written before the verdict seeds were run; dev = seeds 1-3, iteration allowed there):
//! verdict sets 55-57 and 58-60, run once. Win: on both sets AND for both teachers (ε = 0 and 0.1), spoken success
//! >= given-kind success - 5 points, AND McNemar exact (spoken vs random kind) has spoken-only > random-only with
//! p < 0.05. Also reported: recognition on held-out voices, grounding accuracy after N = 5, 20, 80 utterances.

use crate::l1::{self, Mode, NP, carry, see};
use crate::l2::{self, Tracker, patch_owners};
use crate::l3::{aim, argmax, blobs};
use crate::l3b::Kinds;
use crate::l3c::{self, Hook, M, MIN_OBS, own_patches};
use crate::l4::{Ctx, occupancy};
use crate::l5::{self, Goal, Mind, rate};
use crate::l5fair::{fair_goal, mcnemar, pct};
use crate::pixel::{CELL, G, NOOP, Pos, Truth, World, neighbor};
use crate::stats;
use keyframe::audio::{DIM, MELS, features};
use keyframe::model::{Config, Model, Rng};
use std::collections::VecDeque;

pub const SELF: usize = 0;
pub const STILL: usize = 1;
pub const YOUNG: usize = 2;
pub const NC: usize = 3 + 8; // + L3b's MAX_KINDS
const CAT: [&str; 3] = ["SELF", "STILL", "YOUNG"];
pub const WORDS: [&str; 4] = ["me", "box", "bug", "rock"]; // index = true type (Truth::kind: body, block, distractor, static)
const P_SAY: f32 = 0.1;
const EPS: [f32; 2] = [0.0, 0.1];
const CURVE: [usize; 3] = [5, 20, 80];
const WORLDS: u64 = 200;
pub(crate) const GOAL_STEPS: usize = 60; // as l5's cell budget
const DIST: (usize, usize) = (2, 5);

// ---------------- learner side: learner state only ----------------

/// The agent's own kind of track `i`: YOUNG until MIN_OBS frames or while it matches no kind, else KIND j.
pub fn category(tr: &Tracker, km: &Kinds, i: usize) -> usize {
    let t = &tr.tracks[i];
    if t.frames < MIN_OBS { YOUNG } else { km.peek(t).map_or(YOUNG, |j| 3 + j) }
}

/// What the agent attends this step and its kind of it: the thing in the patch it walked into, else a thing in its
/// 8-neighbourhood (fixed scan order), else itself if it acted. Things: non-own tracks, untracked still blobs.
pub(crate) fn attend(h: &Hook) -> Option<usize> {
    let (me, pl) = (h.me, h.pre_labels);
    let own = |p: usize| p == me || (pl[me].is_some() && pl[p] == pl[me]);
    let thing = |p: usize| -> Option<usize> {
        if own(p) {
            return None;
        }
        if let Some(i) = pl[p] {
            return Some(category(h.tr, h.km, i));
        }
        h.blobs.iter().any(|b| b.contains(&p) && b.iter().all(|&x| own(x) || pl[x].is_none())).then_some(STILL)
    };
    if let Some(c) = aim(me, h.a).and_then(thing) {
        return Some(c);
    }
    let (x, y) = ((me % NP) as isize, (me / NP) as isize);
    for (dx, dy) in [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
        let (u, v) = (x + dx, y + dy);
        if (0..NP as isize).contains(&u) && (0..NP as isize).contains(&v) {
            if let Some(c) = thing(v as usize * NP + u as usize) {
                return Some(c);
            }
        }
    }
    (h.a != NOOP).then_some(SELF)
}

/// Meaning of each word: argmax over categories it co-occurred with of the Laplace-smoothed PMI. None = never heard.
pub fn pmi_bind(n: &[[usize; NC]]) -> Vec<Option<usize>> {
    let nw = n.len() as f64;
    let total = n.iter().flatten().sum::<usize>() as f64 + nw * NC as f64;
    let nc: Vec<f64> = (0..NC).map(|c| n.iter().map(|r| r[c]).sum::<usize>() as f64).collect();
    n.iter()
        .map(|r| {
            let rw = r.iter().sum::<usize>() as f64;
            let pmi = |c: usize| ((r[c] as f64 + 1.0) * total / ((rw + NC as f64) * (nc[c] + nw))).ln();
            (0..NC).filter(|&c| r[c] > 0).max_by(|&a, &b| pmi(a).total_cmp(&pmi(b)).then(b.cmp(&a)))
        })
        .collect()
}

/// Pushable by the kind's L4 counts (L5's rule), or no push evidence yet: then a still thing may be one.
pub(crate) fn may_be_pushable(c: usize, cx: &Ctx) -> bool {
    c == YOUNG || (c >= 3 && cx.pk.get(c - 3).is_none_or(|k| k[0].0 == 0 || (rate(k[0]) > 0.5 && rate(k[1]) < 0.5)))
}

/// The thing of category `c` the agent acts on (a patch): the track of it nearest the target; for STILL, or when
/// there is none and the category may be pushable, the still blob nearest the target (L5c's unknown-kind object).
/// Only salient patches of a track count. Ties: nearest to me.
pub(crate) fn pick(c: usize, m: &Mind, goal: usize) -> Option<usize> {
    let me = argmax(&m.trace);
    let own = own_patches(me, &m.tr);
    let md = |p: usize, q: usize| (p % NP).abs_diff(q % NP) + (p / NP).abs_diff(q / NP);
    let d = |p: usize| (md(p, goal), md(p, me), p);
    let sal = crate::l3::salient(&m.prev); // a track patch showing nothing is a ghost, not a thing
    let mut cands: Vec<usize> = Vec::new();
    if c != STILL {
        for (i, t) in m.tr.tracks.iter().enumerate() {
            if t.dead || t.missed > 0 || category(&m.tr, &m.km, i) != c {
                continue;
            }
            cands.extend((0..NP * NP).filter(|&p| m.tr.labels[p] == Some(i) && !own[p] && sal[p]).min_by_key(|&p| d(p)));
        }
    }
    if cands.is_empty() && (c == STILL || may_be_pushable(c, &m.cx)) {
        cands = blobs(&m.prev).into_iter().filter_map(|b| b.into_iter().filter(|&p| crate::l5c::still_object(p, &own, &m.tr, &m.prev)).min_by_key(|&p| d(p))).collect();
    }
    cands.into_iter().min_by_key(|&p| d(p))
}

/// One perception step after acting `a` (as in `l5::run_arm`). The tracker's ground-truth fields are scoring only.
fn perceive(w: &mut World, m: &mut Mind, me: usize, a: usize) {
    m.tr.aim = Some(aim(me, a));
    w.step(a);
    let next = w.frame();
    let vis = see(Mode::Cells, &m.prev, &next);
    let pmi: Vec<f32> = vis.sym.iter().map(|&f| m.cont.pmi(a, f)).collect();
    let new_trace = carry(&m.trace, &vis.d, &pmi);
    m.cont.learn(a, &vis.sym);
    let t1 = w.truth();
    m.tr.step(&vis, &new_trace, me, &next, &patch_owners(&t1), &l2::homes(&t1));
    (m.trace, m.prev) = (new_trace, next);
}

/// Walk "me" to `goal`: BFS on the occupancy estimate plus patches my own move failed into; stop when I believe I
/// am there. Returns true when the body truly reaches it (scoring).
pub(crate) fn walk(w: &mut World, m: &mut Mind, goal: usize) -> bool {
    let (mut bumped, mut last) = (vec![false; NP * NP], None::<(usize, usize)>);
    for _ in 0..GOAL_STEPS {
        let me = argmax(&m.trace);
        if let Some(q) = last.filter(|l| l.0 == me).and_then(|(pm, pa)| aim(pm, pa)) {
            bumped[q] = true;
        }
        let own = own_patches(me, &m.tr);
        let occ: Vec<bool> = occupancy(&m.prev, &m.tr, &own).iter().zip(&bumped).map(|(&o, &b)| o || b).collect();
        let a = if me == goal { NOOP } else { l3c::step(me, &[goal], &occ) };
        last = (a != NOOP).then_some((me, a));
        perceive(w, m, me, a);
        let b = Truth::home(w.truth().body);
        if b.1 * NP + b.0 == goal {
            return true;
        }
    }
    false
}

// ---------------- speech (copied from keyframe::audio, whose synth and mel_bank are private) ----------------

const RATE: f32 = 22050.0;
const WIN: usize = 512;
const ACCENTS: [&str; 8] = ["en-gb", "en-us", "en-gb-scotland", "en-gb-x-gbclan", "en-gb-x-rp", "en-gb-x-gbcwmd", "en-029", "en-us-nyc"];
const SPEAKERS: [&str; 38] = [
    "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "f1", "f2", "f3", "f4", "f5", "adam", "Alex", "Alicia", "Andrea", "Andy",
    "Annie", "aunty", "belinda", "benjamin", "caleb", "david", "ed", "edward", "grandma", "grandpa", "ian", "john", "linda",
    "max", "Michael", "paul", "quincy", "rob", "robert", "steph",
];

fn held_out(speaker: usize) -> bool {
    speaker % 4 == 3
}

/// (train, test) voices; test = held-out speakers in every accent.
pub fn voices() -> (Vec<String>, Vec<String>) {
    let all = ACCENTS.iter().flat_map(|a| SPEAKERS.iter().enumerate().map(move |(i, s)| (held_out(i), format!("{a}+{s}"))));
    let (te, tr): (Vec<_>, Vec<_>) = all.partition(|x| x.0);
    (tr.into_iter().map(|x| x.1).collect(), te.into_iter().map(|x| x.1).collect())
}

fn synth(voice: &str, text: &str) -> Option<Vec<f32>> {
    let out = std::process::Command::new("espeak-ng").args(["-v", voice, "--stdout", text]).output().ok()?;
    let b = out.stdout;
    let at = b.windows(4).position(|w| w == b"data")? + 8;
    Some(b[at..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect())
}

fn mel_bank() -> Vec<Vec<(usize, f32)>> {
    let mel = |f: f32| 2595.0 * (1.0 + f / 700.0).log10();
    let hz = |m: f32| 700.0 * (10f32.powf(m / 2595.0) - 1.0);
    let (lo, hi) = (mel(60.0), mel(8000.0));
    let edges: Vec<f32> = (0..MELS + 2).map(|i| hz(lo + (hi - lo) * i as f32 / (MELS + 1) as f32) * WIN as f32 / RATE).collect();
    (0..MELS)
        .map(|m| {
            let (l, c, r) = (edges[m], edges[m + 1], edges[m + 2]);
            (l.floor() as usize..=r.ceil() as usize)
                .filter_map(|b| {
                    let f = b as f32;
                    let w = if f < c { (f - l) / (c - l) } else { (r - f) / (r - c) };
                    (w > 0.0).then_some((b, w))
                })
                .collect()
        })
        .collect()
}

pub(crate) type Clips = [Vec<Vec<f32>>; 4]; // per word (index = type), one feature vector per voice

/// Every word in every voice of `vs`, in parallel.
pub(crate) fn clips(vs: &[String]) -> Clips {
    let bank = mel_bank();
    let jobs: Vec<(usize, &String)> = (0..4).flat_map(|w| vs.iter().map(move |v| (w, v))).collect();
    let chunk = jobs.len().div_ceil(std::thread::available_parallelism().map_or(8, |n| n.get()));
    let got: Vec<(usize, Vec<f32>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = jobs.chunks(chunk).map(|part| { let bank = &bank; sc.spawn(move || part.iter().filter_map(|&(w, v)| Some((w, features(&synth(v, WORDS[w])?, bank)?))).collect::<Vec<_>>()) }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut out: Clips = Default::default();
    got.into_iter().for_each(|(w, x)| out[w].push(x));
    out
}

// ---------------- teacher and scoring (ground truth) ----------------

/// The teacher's referent type for this step (0 body, 1 block, 2 distractor, 3 static), or None.
fn referent(h: &Hook) -> Option<usize> {
    let cell = |p: Pos| (p.0 / CELL, p.1 / CELL);
    let b = cell(h.t0.body);
    let objs: Vec<(Pos, usize)> = [(&h.t0.blocks, 1), (&h.t0.distractors, 2), (&h.t0.items, 3)].into_iter().flat_map(|(v, k)| v.iter().map(move |&p| (cell(p), k))).collect();
    if h.a != NOOP {
        let q = neighbor(b, h.a);
        if let Some(&(_, k)) = objs.iter().find(|o| o.0 == q) {
            return Some(k);
        }
    }
    let near = objs.iter().filter(|o| o.0.0.abs_diff(b.0) <= 1 && o.0.1.abs_diff(b.1) <= 1).min_by_key(|o| o.0.0.abs_diff(b.0) + o.0.1.abs_diff(b.1));
    near.map(|o| o.1).or((h.t1.body != h.t0.body).then_some(0))
}

/// One teacher (noise `eps`) over the life's steps (referent, attended category). The draws do not depend on
/// `eps`, so teachers are paired. Trains the sound memory on TRAINING clips only.
struct Taught {
    ids: [usize; 4],                // word type -> word ID (scoring only; the agent sees IDs)
    model: Model,                   // sound -> word ID
    curve: Vec<Vec<Option<usize>>>, // bindings after CURVE[i] utterances (or at the end, if fewer)
    bind: Vec<Option<usize>>,       // after all utterances
    n: usize,
}

fn teach(seed: u64, events: &[(Option<usize>, Option<usize>)], train: &Clips, eps: f32) -> Taught {
    let mut r = Rng::new(seed ^ 0x7EAC_4E55);
    let mut ids = [0, 1, 2, 3];
    for i in (1..4).rev() {
        ids.swap(i, r.below(i + 1));
    }
    let mut model = Model::new(Config::default(), DIM, seed ^ 0x50D);
    let (mut counts, mut curve, mut n) = (vec![[0usize; NC]; 4], Vec::new(), 0);
    for &(truth, cat) in events {
        let Some(t) = truth else { continue };
        let (u_say, u_eps, other, v) = (r.uniform(), r.uniform(), r.below(3), r.next());
        if u_say >= P_SAY {
            continue;
        }
        let said = if u_eps < eps { (t + 1 + other) % 4 } else { t };
        let clips = &train[said];
        model.learn(&clips[(v % clips.len() as u64) as usize], ids[said]);
        if let Some(c) = cat {
            counts[ids[said]][c] += 1;
        }
        n += 1;
        if CURVE.contains(&n) {
            curve.push(pmi_bind(&counts));
        }
    }
    while curve.len() < CURVE.len() {
        curve.push(pmi_bind(&counts));
    }
    Taught { ids, model, curve, bind: pmi_bind(&counts), n }
}

/// A "me" goal from ground truth only: a cell 2-5 from the body, reachable over cells free of walls, items, blocks.
fn me_goal(w: &World, gr: &mut Rng) -> Option<Pos> {
    let free = |p: Pos| p.0 > 0 && p.1 > 0 && p.0 < G - 1 && p.1 < G - 1 && !w.items.contains(&p) && !w.blocks.contains(&p);
    let mut seen = vec![false; G * G];
    seen[w.body.1 * G + w.body.0] = true;
    let mut q = VecDeque::from([w.body]);
    let mut ok = Vec::new();
    while let Some(p) = q.pop_front() {
        for a in 0..4 {
            let n = neighbor(p, a);
            if free(n) && !seen[n.1 * G + n.0] {
                seen[n.1 * G + n.0] = true;
                q.push_back(n);
            }
        }
    }
    for y in 0..G {
        for x in 0..G {
            if seen[y * G + x] && (DIST.0..=DIST.1).contains(&(x.abs_diff(w.body.0) + y.abs_diff(w.body.1))) {
                ok.push((x, y));
            }
        }
    }
    (!ok.is_empty()).then(|| ok[gr.below(ok.len())])
}

const ARMS: [&str; 4] = ["spoken word, teacher eps 0", "spoken word, teacher eps 0.1", "kind given directly", "random kind"];
const PICKED: [&str; 6] = ["walk (SELF)", "block", "distractor", "static", "background", "nothing / unbound"];

/// One arm on one goal: (success, what it acted on, index into PICKED). `typ` 0 = "me", 1 = "box".
fn run(cat: Option<usize>, typ: usize, goal: usize, ws: u64, acts: &[usize], base: &Mind, arm_seed: u64) -> (bool, usize) {
    let mut w: World = l5::replay(ws, acts);
    let mut m = base.clone();
    let Some(c) = cat else { return (false, 5) };
    if c == SELF {
        return (typ == 0 && walk(&mut w, &mut m, goal), 0);
    }
    let Some(obj) = pick(c, &m, goal) else { return (false, 5) };
    let t = w.truth();
    let id = patch_owners(&t)[obj];
    let k = t.kind(id);
    if typ != 1 || k != 1 {
        return (false, k); // not the instructed thing: never credited
    }
    let g = Goal { track: None, kind: None, obj, goal, id };
    (l5::run_arm(4, &mut w, &mut m, &g, &mut Rng::new(arm_seed)).success == 1, k)
}

pub(crate) struct SeedOut {
    pub rows: Vec<(usize, [(bool, usize); 4])>, // (goal type, per arm)
    taught: Vec<Taught>,
    major: Vec<usize>,         // per category: majority referent type (4 = none), over the teaching steps
    given: Vec<Option<usize>>, // per type: the noise-free exhaustive binding
    recog: Vec<(usize, usize)>, // per teacher: held-out clips right, total
}

/// `l6b`: arms 1 and 2 become L6b (src/l6b.rs): spoken (eps 0) and given kind, with try-before-committing picking.
pub(crate) fn seed_run(seed: u64, train: &Clips, test: &Clips, l6b: bool) -> SeedOut {
    let (mut cont, _) = l1::train(seed, Mode::Cells);
    let mut r = Rng::new(seed ^ 0x0013_A3F0); // same action RNG and worlds as l5fair
    let (mut km, mut m, mut cx) = (Kinds::default(), M::default(), Ctx { contextual: true, ..Default::default() });
    let mut events: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    for ep in 0..25u64 {
        let mut hook = |h: &Hook| events.push((referent(h), attend(h)));
        l3c::episode_hook(&mut World::new(2_000_000 + seed * 1000 + ep), 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx), Some(&mut hook));
    }
    let taught: Vec<Taught> = EPS.iter().map(|&e| teach(seed, &events, train, e)).collect();
    // scoring: each category's majority referent; the exhaustive noise-free binding (given-kind arm)
    let mut tab = vec![[0usize; NC]; 5];
    events.iter().for_each(|&(t, c)| if let Some(c) = c { tab[t.unwrap_or(4)][c] += 1 });
    let major: Vec<usize> = (0..NC).map(|c| (0..5).max_by_key(|&t| (tab[t][c], std::cmp::Reverse(t))).unwrap()).collect();
    let given = pmi_bind(&tab[..4]);
    let present: Vec<usize> = (0..NC).filter(|&c| (0..5).any(|t| tab[t][c] > 0)).collect();
    let recog = taught.iter().map(|t| ((0..4).map(|w| test[w].iter().filter(|x| t.model.predict(x) == Some(t.ids[w])).count()).sum(), test.iter().map(|v| v.len()).sum())).collect();

    let mut gr = Rng::new(seed ^ 0x0006_60A1); // goals, voices and random kinds (ground truth / no arm)
    let mut rows = Vec::new();
    for ep in 0..WORLDS {
        let ws = 3_000_000 + seed * 1000 + ep;
        let mut w = World::new(ws);
        let (mut tr, trace, prev, acts) = l3c::episode_in(&mut w, 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
        let typ = gr.below(2);
        let Some((gx, gy)) = (if typ == 1 { fair_goal(&w, &mut gr).map(|x| x.1) } else { me_goal(&w, &mut gr) }) else { continue };
        let clip = &test[typ][gr.below(test[typ].len())];
        let rand = present[gr.below(present.len())];
        tr.aim = None;
        let base = Mind { prev, trace, tr, cont: cont.clone(), km: km.clone(), cx: cx.clone(), look: Default::default() };
        let spoken = |t: &Taught| t.model.predict(clip).and_then(|id| t.bind[id]);
        let cats = [spoken(&taught[0]), spoken(&taught[if l6b { 0 } else { 1 }]), given[typ], Some(rand)];
        let arm_seed = seed * 7_777 + ep * 31 + 5;
        let b = |i: usize| l6b && (i == 1 || i == 2);
        rows.push((typ, std::array::from_fn(|i| if b(i) { crate::l6b::run(cats[i], typ, gy * NP + gx, ws, &acts, &base, arm_seed) } else { run(cats[i], typ, gy * NP + gx, ws, &acts, &base, arm_seed) })));
    }
    SeedOut { rows, taught, major, given, recog }
}

fn cat_name(c: Option<usize>, major: &[usize]) -> String {
    let typ = ["me", "box", "bug", "rock", "none"];
    match c {
        None => "unbound".into(),
        Some(c) => format!("{}({})", if c < 3 { CAT[c].to_string() } else { format!("KIND{}", c - 3) }, typ[major[c]]),
    }
}

/// Fraction of the 4 words whose bound category's majority referent is the word's type.
fn grounding(t: &Taught, bind: &[Option<usize>], major: &[usize]) -> f32 {
    (0..4).filter(|&w| bind[t.ids[w]].is_some_and(|c| major[c] == w)).count() as f32 / 4.0
}

/// Prints one set; returns per teacher (spoken %, given %, McNemar b, c, p vs random).
fn table(seeds: &[u64], rs: &[SeedOut]) -> Vec<(f32, f32, usize, usize, f64)> {
    let rows: Vec<&(usize, [(bool, usize); 4])> = rs.iter().flat_map(|s| s.rows.iter()).collect();
    let n = rows.len();
    println!("\nseeds {seeds:?}: {n} goals ({} box, {} me)", rows.iter().filter(|r| r.0 == 1).count(), rows.iter().filter(|r| r.0 == 0).count());
    for (s, o) in seeds.iter().zip(rs) {
        let bound = |t: &Taught| (0..4).map(|w| format!("{}->{}", WORDS[w], cat_name(t.bind[t.ids[w]], &o.major))).collect::<Vec<_>>().join(" ");
        println!("seed {s}: utterances {}; bindings eps 0: {}; eps 0.1: {}; given: {}", o.taught[0].n, bound(&o.taught[0]), bound(&o.taught[1]), (0..4).map(|w| format!("{}->{}", WORDS[w], cat_name(o.given[w], &o.major))).collect::<Vec<_>>().join(" "));
    }
    println!("| teacher | word recognition, held-out voices | grounding after 5 | 20 | 80 | all utterances |\n|---|---|---|---|---|---|");
    for (e, eps) in EPS.iter().enumerate() {
        let (ok, tot) = rs.iter().fold((0, 0), |a, o| (a.0 + o.recog[e].0, a.1 + o.recog[e].1));
        let g = |f: &dyn Fn(&SeedOut) -> f32| stats(&rs.iter().map(f).collect::<Vec<_>>());
        let curve: Vec<String> = (0..CURVE.len()).map(|i| g(&|o: &SeedOut| grounding(&o.taught[e], &o.taught[e].curve[i], &o.major))).collect();
        println!("| eps {eps} | {ok}/{tot} = {:.1}% | {} | {} |", pct(ok, tot), curve.join(" | "), g(&|o: &SeedOut| grounding(&o.taught[e], &o.taught[e].bind, &o.major)));
    }
    println!("| arm | success (pooled) | box goals | me goals | per seed, mean [min,max] |\n|---|---|---|---|---|");
    let succ = |i: usize, typ: Option<usize>| {
        let v: Vec<_> = rows.iter().filter(|r| typ.is_none_or(|t| r.0 == t)).collect();
        (v.iter().filter(|r| r.1[i].0).count(), v.len())
    };
    for (i, name) in ARMS.iter().enumerate() {
        let ((s, n), (sb, nb), (sm, nm)) = (succ(i, None), succ(i, Some(1)), succ(i, Some(0)));
        let per = stats(&rs.iter().map(|o| pct(o.rows.iter().filter(|r| r.1[i].0).count(), o.rows.len())).collect::<Vec<_>>());
        println!("| {name} | {s}/{n} = {:.1}% | {sb}/{nb} = {:.1}% | {sm}/{nm} = {:.1}% | {per} |", pct(s, n), pct(sb, nb), pct(sm, nm));
    }
    println!("| arm | acted on, box goals: {} |\n|---|---|", PICKED.join(" / "));
    for (i, name) in ARMS.iter().enumerate() {
        println!("| {name} | {} |", (0..PICKED.len()).map(|k| rows.iter().filter(|r| r.0 == 1 && r.1[i].1 == k).count().to_string()).collect::<Vec<_>>().join(" / "));
    }
    let disc = |x: usize, y: usize| (rows.iter().filter(|r| r.1[x].0 && !r.1[y].0).count(), rows.iter().filter(|r| !r.1[x].0 && r.1[y].0).count());
    (0..EPS.len())
        .map(|e| {
            let (b, c) = disc(e, 3);
            let (b2, c2) = disc(e, 2);
            println!("eps {}: McNemar spoken vs random kind b = {b}, c = {c}, p = {:.4}; spoken vs given kind b = {b2}, c = {c2}, p = {:.4}", EPS[e], mcnemar(b, c), mcnemar(b2, c2));
            (pct(succ(e, None).0, n), pct(succ(2, None).0, n), b, c, mcnemar(b, c))
        })
        .collect()
}

/// `new`: the verdict sets 55-57 and 58-60, run once. Otherwise the dev set 1-3.
pub fn main(new: bool) {
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![55, 56, 57], vec![58, 59, 60]] } else { vec![vec![1, 2, 3]] };
    let (vtr, vte) = voices();
    let (train, test) = (clips(&vtr), clips(&vte));
    println!(
        "L6, cells: words for things. Teacher P_SAY {P_SAY}, eps {EPS:?}; {} training voices, {} held-out voices ({} / {} clips, synthesis {:.1}s); {WORLDS} goal worlds per seed, {GOAL_STEPS} steps per goal.",
        vtr.len(), vte.len(), train.iter().map(|v| v.len()).sum::<usize>(), test.iter().map(|v| v.len()).sum::<usize>(), start.elapsed().as_secs_f32()
    );
    let mut verdict = Vec::new();
    for s in &sets {
        let rs: Vec<SeedOut> = std::thread::scope(|sc| s.iter().map(|&x| { let (a, b) = (&train, &test); sc.spawn(move || seed_run(x, a, b, false)) }).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        verdict.push(table(s, &rs));
    }
    if new {
        // Pre-registered (module doc).
        let ok = verdict.iter().flatten().all(|&(sp, gv, b, c, p)| sp >= gv - 5.0 && b > c && p < 0.05);
        let txt: Vec<String> = verdict.iter().flatten().map(|(sp, gv, b, c, p)| format!("{sp:.1}% vs given {gv:.1}% (b {b}, c {c}, p {p:.4})")).collect();
        println!("\nverdict (sets x teachers eps 0, 0.1): {}; L6 WINS: {ok}", txt.join("; "));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmi_binds_the_right_kind_on_a_scripted_table() {
        // 4 words x 11 categories. "me" mostly with SELF; "box" with KIND1 (pure) and sometimes STILL; "bug" with
        // KIND0; "rock" with STILL. A rare category (KIND5, seen once, with "box") must not win on raw PMI's rare bias.
        let mut n = vec![[0usize; NC]; 4];
        (n[0][SELF], n[0][STILL]) = (300, 10);
        (n[1][3 + 1], n[1][STILL], n[1][3 + 5], n[1][SELF]) = (40, 30, 1, 20);
        (n[2][3], n[2][SELF], n[2][YOUNG]) = (25, 15, 5);
        (n[3][STILL], n[3][SELF]) = (35, 10);
        assert_eq!(pmi_bind(&n), vec![Some(SELF), Some(3 + 1), Some(3), Some(STILL)]);
        n[1] = [0; NC];
        assert_eq!(pmi_bind(&n)[1], None, "an unheard word has no meaning");
        // raw (unsmoothed) PMI would pick the rare category here
        let mut m = vec![[0usize; NC]; 2];
        (m[0][3 + 5], m[0][3 + 1], m[1][3 + 1], m[1][SELF]) = (1, 10, 2, 50);
        assert_eq!(pmi_bind(&m)[0], Some(3 + 1));
    }

    #[test]
    fn attention_and_kinds_use_learner_state_only() {
        // Structural: the learner section reads no ground truth (the hook's t0/t1 are the teacher's).
        let src = include_str!("l6.rs");
        let body = &src[src.find("// ---------------- learner side").unwrap()..src.find("// ---------------- speech").unwrap()];
        for bad in [".t0", ".t1", "referent", "w.blocks", "w.items", "patch_owners(&w"] {
            assert!(!body.contains(bad), "learner side reads ground truth: {bad}");
        }
        // Behavioral: moving every true object does not change what the agent attends or its kind of it.
        let mut tr = Tracker::new();
        let me = 5 * NP + 5;
        tr.labels[me + 1] = Some(0);
        tr.tracks.push(crate::l2::Track { frames: 3, owner: vec![0; crate::pixel::N_OBJECTS + 1], ..Default::default() });
        let km = Kinds::default();
        let w = World::new(3);
        let (t0, mut t1) = (w.truth(), w.truth());
        let labels = tr.labels.clone();
        let blob = vec![vec![me - NP]];
        let h = |a, t1: &Truth| attend(&Hook { me, a, pre_labels: &labels, blobs: &blob, tr: &tr, km: &km, t0: &t0, t1 });
        assert_eq!(h(3, &t1), Some(YOUNG), "walked into a young track");
        assert_eq!(h(0, &t1), Some(STILL), "walked into a still blob");
        assert_eq!(h(1, &t1), Some(STILL), "nothing ahead: the first thing in the 8-neighbourhood (up)");
        t1.body = (0, 0);
        t1.blocks.clear();
        assert_eq!(h(3, &t1), Some(YOUNG));
        let lone = vec![None; NP * NP];
        assert_eq!(attend(&Hook { me, a: 2, pre_labels: &lone, blobs: &[], tr: &tr, km: &km, t0: &t0, t1: &t1 }), Some(SELF));
        assert_eq!(attend(&Hook { me, a: NOOP, pre_labels: &lone, blobs: &[], tr: &tr, km: &km, t0: &t0, t1: &t1 }), None);
    }

    #[test]
    fn held_out_voices_are_never_used_in_training() {
        let (tr, te) = voices();
        assert_eq!(tr.len() + te.len(), ACCENTS.len() * SPEAKERS.len());
        assert_eq!(te.len(), ACCENTS.len() * 9, "9 of 38 speakers, every accent");
        let spk = |v: &String| v.split('+').nth(1).unwrap().to_string();
        let (a, b): (std::collections::HashSet<_>, std::collections::HashSet<_>) = (tr.iter().map(spk).collect(), te.iter().map(spk).collect());
        assert!(a.is_disjoint(&b), "whole speakers are held out");
        // `teach` only receives training clips: a teacher given empty test-voice sets still learns, and its
        // model recognizes only what the training clips taught.
        let train: Clips = std::array::from_fn(|w| vec![(0..DIM).map(|i| ((i / 192) == w) as u8 as f32).collect()]);
        let events: Vec<_> = (0..200).map(|i| (Some(i % 4), Some(SELF))).collect();
        let t = teach(1, &events, &train, 0.0);
        assert!(t.n > 0);
        assert!((0..4).all(|w| t.model.predict(&train[w][0]) == Some(t.ids[w])));
    }
}
