//! L6b: try before committing. L6's speech, grounding and goals unchanged; only how a "box" instruction picks its
//! object changes. Cell world.
//!
//! 1. Appearance evidence for kinds: none to be had. `pixel.rs` draws every object's texture independently from a
//!    uniform random base color (`texture`), per object and per world: two blocks of one world are as unlike as a
//!    block and a rock. `looks` measures it (ground truth, scoring only) and `main` prints it. So no appearance
//!    model is learned; ranking uses behavior evidence only.
//! 2. Candidates (learner state only, `ranked`), best first, by (tier, distance to the target, distance to me):
//!    tier 0, a track of the bound category, or a young track, that moved when I pushed it with free space beyond
//!    (L4's `dctx`); tier 1, any other track of the bound category; tier 2, (if the category may be pushable, L6's
//!    rule) a still blob as an unknown-kind object (L5c). Tracks of other known kinds, young tracks without such a
//!    move, and tracks I pushed into free space that never moved are no candidates. Ghosts are filtered out with
//!    perception v2 (`filled`): a candidate patch must be salient and filled by one `percept::segments` segment
//!    (all four 2x2-pixel cells; things are patch-sized in the cell world). Salient floor patches fail this too.
//!    `follow` runs L5c (`l5::run_arm_for` arm 6) on the best untried candidate with the steps left. Arm 6 gives up
//!    when no plan exists at the start or when its first push leaves the object in place (L5c plans a push only
//!    when it predicts a move, so with free space beyond in its occupancy estimate); the candidate is then marked
//!    and the next one tried. After one push that moved it, the arm is plain L5c to the end of the budget.
//!    Arm 6 also plans on a cleaner occupancy (set on dev): the instructed target is taken to be free, and inside
//!    the outer ring only `filled` patches count as occupied (failed moves and pushes still mark patches).
//!
//! Pre-registered (written before the verdict seeds were run; dev = seeds 1-3): verdict sets 61-63 and 64-66, run
//! once. Arms: L6 (spoken, eps 0, as is), L6b (spoken, eps 0), kind given directly + L6b picking (upper bound),
//! random kind (L6 as is). Win: L6b's box-goal success beats L6's by >= 10 points on both sets, AND McNemar exact
//! pooled over both sets' box goals has L6b-only > L6-only with p < 0.05. "Me" goals are reported.

use crate::l1::NP;
use crate::l3::{argmax, blobs, salient};
use crate::l3c::own_patches;
use crate::l5::{self, Goal, Mind};
use crate::l6::{SELF, STILL, YOUNG, category, may_be_pushable, walk};
use crate::pixel::World;
use keyframe::model::Rng;

// ---------------- learner side: learner state only ----------------

/// Candidates given up on this goal: patches (still things stay put) and tracks.
#[derive(Default)]
pub(crate) struct Tried {
    patches: Vec<usize>,
    tracks: Vec<usize>,
}

/// Per patch: a thing fills it (cell world; things are patch-sized). One perception-v2 segment (outer ring and my
/// own patches excluded) holds all four of the patch's 2x2-pixel cells. Salient floor patches and ghost tracks fail.
pub(crate) fn filled(prev: &[f32], own: &[bool]) -> Vec<bool> {
    let (nc, mut fill) = (crate::pixel::PX / 2, vec![0usize; NP * NP]);
    for s in crate::percept::segments(prev, |p| !crate::percept::ring(p) && !own[p]) {
        let mut n = vec![0usize; NP * NP];
        s.cells.iter().for_each(|&c| n[c / nc / 2 * NP + c % nc / 2] += 1);
        (0..NP * NP).for_each(|p| fill[p] = fill[p].max(n[p]));
    }
    fill.iter().map(|&n| n == 4).collect()
}

/// Candidates for an object instruction of category `c`, best first: (patch, track).
pub(crate) fn ranked(c: usize, m: &Mind, goal: usize, tried: &Tried) -> Vec<(usize, Option<usize>)> {
    let me = argmax(&m.trace);
    let own = own_patches(me, &m.tr);
    let md = |p: usize, q: usize| (p % NP).abs_diff(q % NP) + (p / NP).abs_diff(q / NP);
    let d = |p: usize| (md(p, goal), md(p, me), p);
    let sal = salient(&m.prev);
    let seg = filled(&m.prev, &own);
    let mut out: Vec<(usize, (usize, usize, usize), usize, Option<usize>)> = Vec::new();
    for (i, t) in m.tr.tracks.iter().enumerate() {
        let cat = category(&m.tr, &m.km, i);
        if t.dead || t.missed > 0 || tried.tracks.contains(&i) || (cat != c && (cat != YOUNG || t.dctx[0].1 == 0)) || (t.dctx[0].0 > 0 && t.dctx[0].1 == 0) {
            continue;
        }
        let tier = if t.dctx[0].1 > 0 { 0 } else if cat == c { 1 } else { 2 };
        if let Some(p) = (0..NP * NP).filter(|&p| m.tr.labels[p] == Some(i) && !own[p] && sal[p] && seg[p]).min_by_key(|&p| d(p)) {
            out.push((tier, d(p), p, Some(i)));
        }
    }
    if c == STILL || may_be_pushable(c, &m.cx) {
        for b in blobs(&m.prev) {
            if let Some(p) = b.into_iter().filter(|&p| seg[p] && !tried.patches.contains(&p) && crate::l5c::still_object(p, &own, &m.tr, &m.prev)).min_by_key(|&p| d(p)) {
                out.push((2, d(p), p, None));
            }
        }
    }
    out.sort();
    out.into_iter().map(|x| (x.2, x.3)).collect()
}

/// Follows an object instruction of category `c` in `w` with `GOAL_STEPS` steps: L5c on the best untried
/// candidate; when it gives up, mark it and try the next. Returns (the last candidate's `ident`, the
/// arm's last `Out`, candidates tried). `ident` is the caller's: it only labels `Goal::id`, which the arm uses for
/// scoring, never for acting.
pub(crate) fn follow(c: usize, goal: usize, w: &mut World, m: &mut Mind, r: &mut Rng, mut ident: impl FnMut(&World, usize) -> i8) -> Option<(i8, l5::Out, usize)> {
    let (mut tried, mut left, mut last, mut n) = (Tried::default(), crate::l6::GOAL_STEPS, None, 0);
    while left > 0 {
        let Some(&(obj, track)) = ranked(c, m, goal, &tried).first() else { break };
        let id = ident(w, obj);
        let o = l5::run_arm_for(6, w, m, &Goal { track: None, kind: None, obj, goal, id }, r, left);
        (left, n) = (left - o.used, n + 1);
        let rejected = o.rejected;
        last = Some((id, o, n));
        if !rejected {
            break;
        }
        tried.patches.push(obj);
        tried.tracks.extend(track);
    }
    last
}

// ---------------- harness and scoring (ground truth) ----------------

/// One L6b arm on one goal: (success, PICKED index of the last candidate + 10 x candidates tried). `typ` 0 = "me",
/// 1 = "box". "Me" is L6's walk; success is credited only for a true block that reaches the target.
pub(crate) fn run(cat: Option<usize>, typ: usize, goal: usize, ws: u64, acts: &[usize], base: &Mind, arm_seed: u64) -> (bool, usize) {
    let mut w: World = l5::replay(ws, acts);
    let mut m = base.clone();
    let Some(c) = cat else { return (false, 5) };
    if c == SELF {
        return (typ == 0 && walk(&mut w, &mut m, goal), 0);
    }
    let ident = |w: &World, p: usize| crate::l2::patch_owners(&w.truth())[p];
    match follow(c, goal, &mut w, &mut m, &mut Rng::new(arm_seed), ident) {
        None => (false, 5),
        Some((id, o, n)) => {
            let k = w.truth().kind(id);
            (typ == 1 && k == 1 && o.success == 1, k + 10 * n)
        }
    }
}

/// Ground truth: do looks predict type? Mean color of each object's cell in the first frame of `n` worlds.
/// Returns (mean color distance, same type / different type, within a world; nearest-centroid type accuracy
/// across worlds, centroids from the first half; majority-type rate). Types: body, block, distractor, item.
pub(crate) fn looks(n: u64) -> (f32, f32, f32, f32) {
    let objs: Vec<Vec<([f32; 3], usize)>> = (0..n)
        .map(|s| {
            let mut w = World::new(9_000_000 + s);
            let (f, t) = (w.frame(), w.truth());
            let os = std::iter::once((t.body, 0)).chain(t.blocks.iter().map(|&p| (p, 1))).chain(t.distractors.iter().map(|&p| (p, 2))).chain(t.items.iter().map(|&p| (p, 3)));
            os.map(|(p, k)| {
                let mut c = [0f32; 3];
                for i in 0..crate::pixel::CELL * crate::pixel::CELL {
                    let px = ((p.1 + i / crate::pixel::CELL) * crate::pixel::PX + p.0 + i % crate::pixel::CELL) * 3;
                    (0..3).for_each(|ch| c[ch] += f[px + ch] / 16.0);
                }
                (c, k)
            })
            .collect()
        })
        .collect();
    let dist = |a: &[f32; 3], b: &[f32; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt();
    let (mut same, mut diff) = ((0f32, 0usize), (0f32, 0usize));
    for o in &objs {
        for i in 0..o.len() {
            for j in i + 1..o.len() {
                let x = if o[i].1 == o[j].1 { &mut same } else { &mut diff };
                (x.0, x.1) = (x.0 + dist(&o[i].0, &o[j].0), x.1 + 1);
            }
        }
    }
    let half = objs.len() / 2;
    let mut cen = [([0f32; 3], 0f32); 4];
    objs[..half].iter().flatten().for_each(|(c, k)| {
        (0..3).for_each(|i| cen[*k].0[i] += c[i]);
        cen[*k].1 += 1.0;
    });
    let cen: Vec<[f32; 3]> = cen.iter().map(|(s, n)| s.map(|v| v / n)).collect();
    let test: Vec<&([f32; 3], usize)> = objs[half..].iter().flatten().collect();
    let right = test.iter().filter(|(c, k)| (0..4).min_by(|&a, &b| dist(c, &cen[a]).total_cmp(&dist(c, &cen[b]))) == Some(*k)).count();
    let major = test.iter().filter(|(_, k)| *k == 3).count();
    (same.0 / same.1 as f32, diff.0 / diff.1 as f32, right as f32 / test.len() as f32, major as f32 / test.len() as f32)
}

const ARMS: [&str; 4] = ["L6 (spoken, eps 0, as is)", "L6b (spoken, eps 0)", "kind given directly + L6b picking", "random kind (L6)"];
const PICKED: [&str; 6] = ["walk (SELF)", "block", "distractor", "static", "background", "nothing / unbound"];

/// Prints one set; returns (L6 box successes, L6b box successes, box goals, L6b-only, L6-only) on box goals.
fn table(seeds: &[u64], rs: &[crate::l6::SeedOut]) -> (usize, usize, usize, usize, usize) {
    use crate::l5fair::{mcnemar, pct};
    let rows: Vec<&(usize, [(bool, usize); 4])> = rs.iter().flat_map(|s| s.rows.iter()).collect();
    let (bx, me): (Vec<_>, Vec<_>) = rows.iter().partition(|r| r.0 == 1);
    println!("\nseeds {seeds:?}: {} goals ({} box, {} me)", rows.len(), bx.len(), me.len());
    println!("| arm | box goals | me goals | all |\n|---|---|---|---|");
    let s = |v: &[&&(usize, [(bool, usize); 4])], i: usize| v.iter().filter(|r| r.1[i].0).count();
    for (i, name) in ARMS.iter().enumerate() {
        let (sb, sm) = (s(&bx, i), s(&me, i));
        println!("| {name} | {sb}/{} = {:.1}% | {sm}/{} = {:.1}% | {}/{} = {:.1}% |", bx.len(), pct(sb, bx.len()), me.len(), pct(sm, me.len()), sb + sm, rows.len(), pct(sb + sm, rows.len()));
    }
    println!("| arm | acted on last, box goals: {} | candidates tried / box goal |\n|---|---|---|", PICKED.join(" / "));
    for (i, name) in ARMS.iter().enumerate() {
        let tries = if i == 1 || i == 2 { format!("{:.2}", bx.iter().map(|r| r.1[i].1 / 10).sum::<usize>() as f32 / bx.len().max(1) as f32) } else { "1 (no retry)".into() };
        println!("| {name} | {} | {tries} |", (0..PICKED.len()).map(|k| bx.iter().filter(|r| r.1[i].1 % 10 == k).count().to_string()).collect::<Vec<_>>().join(" / "));
    }
    let disc = |v: &[&&(usize, [(bool, usize); 4])], x: usize, y: usize| (v.iter().filter(|r| r.1[x].0 && !r.1[y].0).count(), v.iter().filter(|r| !r.1[x].0 && r.1[y].0).count());
    let (b, c) = disc(&bx, 1, 0);
    let (bm, cm) = disc(&me, 1, 0);
    let (bg, cg) = disc(&bx, 2, 1);
    println!("box goals: McNemar L6b vs L6 b = {b}, c = {c}, p = {:.4}; given + L6b vs L6b b = {bg}, c = {cg}, p = {:.4}. me goals: L6b vs L6 b = {bm}, c = {cm}", mcnemar(b, c), mcnemar(bg, cg));
    (s(&bx, 0), s(&bx, 1), bx.len(), b, c)
}

/// `new`: the verdict sets 61-63 and 64-66, run once. Otherwise the dev set 1-3.
pub fn main(new: bool) {
    use crate::l5fair::{mcnemar, pct};
    let start = std::time::Instant::now();
    let sets: Vec<Vec<u64>> = if new { vec![vec![61, 62, 63], vec![64, 65, 66]] } else { vec![vec![1, 2, 3]] };
    let (same, diff, acc, major) = looks(1000);
    println!("L6b, cells: try before committing. Looks (1000 worlds, ground truth): mean color distance same type {same:.3} vs different type {diff:.3} within a world; nearest type centroid across worlds {:.1}% (majority type {:.1}%): looks do not predict type, so no appearance model.", 100.0 * acc, 100.0 * major);
    let (vtr, vte) = crate::l6::voices();
    let (train, test) = (crate::l6::clips(&vtr), crate::l6::clips(&vte));
    let mut t = Vec::new();
    for s in &sets {
        let rs: Vec<crate::l6::SeedOut> = std::thread::scope(|sc| s.iter().map(|&x| { let (a, b) = (&train, &test); sc.spawn(move || crate::l6::seed_run(x, a, b, true)) }).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        t.push(table(s, &rs));
    }
    if new {
        // Pre-registered (module doc).
        let per = t.iter().all(|&(l6, l6b, n, _, _)| pct(l6b, n) >= pct(l6, n) + 10.0);
        let (b, c) = t.iter().fold((0, 0), |a, x| (a.0 + x.3, a.1 + x.4));
        let p = mcnemar(b, c);
        let txt: Vec<String> = t.iter().map(|&(l6, l6b, n, _, _)| format!("{:.1}% vs {:.1}%", pct(l6b, n), pct(l6, n))).collect();
        println!("\nverdict: box goals L6b vs L6 per set: {}; pooled McNemar b = {b}, c = {c}, p = {p:.4}; L6b WINS: {}", txt.join(", "), per && b > c && p < 0.05);
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l2::{Track, Tracker};
    use crate::pixel::N_OBJECTS;

    #[test]
    fn looks_do_not_predict_kind_so_no_appearance_model_is_learned() {
        // Within a world, same-type objects are no closer in color than different-type ones, and type centroids
        // from other worlds classify no better than always guessing the majority type (items).
        let (same, diff, acc, major) = looks(400);
        assert!((same - diff).abs() < 0.1 * diff, "same {same} vs diff {diff}");
        assert!(acc < major + 0.05, "nearest centroid {acc} vs majority {major}");
    }

    #[test]
    fn a_failed_test_push_moves_on_to_the_next_candidate() {
        // Scripted room: me at (3,6); a rock (static item) at (5,5), next to the target (6,5); a box at (4,8),
        // three patches from the target. Ranking tries the rock first (nearer the target); its first push fails,
        // so it is marked and the box is tried, pushed, and brought to the target.
        let (cont, _) = crate::l1::train(1, crate::l1::Mode::Cells);
        let mut w = World::new(1);
        w.distractors.clear();
        (w.body, w.items, w.blocks) = ((3, 6), vec![(5, 5)], vec![(4, 8)]);
        let at = |x: usize, y: usize| y * NP + x;
        let mut trace = vec![0f32; NP * NP];
        trace[at(3, 6)] = 20.0;
        let cx = crate::l4::Ctx { contextual: true, pstill: [(10, 6), (10, 0)], ..Default::default() };
        let mut m = Mind { prev: w.frame(), trace, tr: Tracker::new(), cont, km: Default::default(), cx, look: Default::default() };
        let goal = at(6, 5);
        let first = ranked(STILL, &m, goal, &Tried::default());
        assert_eq!(first.iter().map(|x| x.0).collect::<Vec<_>>(), vec![at(5, 5), at(4, 8)], "rock first, then box");
        let mut seen = Vec::new();
        let ident = |w: &World, p: usize| crate::l2::patch_owners(&w.truth())[p];
        let (id, o, n) = follow(STILL, goal, &mut w, &mut m, &mut Rng::new(1), |w: &World, p: usize| {
            let id = ident(w, p);
            seen.push(w.truth().kind(id));
            id
        })
        .unwrap();
        assert_eq!(seen, vec![3, 1], "tried the rock, then the box");
        assert!(o.success == 1 && n == 2 && w.truth().kind(id) == 1, "box brought to the target: {o:?}");
    }

    #[test]
    fn l6b_uses_learner_state_only() {
        // Structural: the learner section reads no ground truth.
        let src = include_str!("l6b.rs");
        let body = &src[src.find("// ---------------- learner side").unwrap()..src.find("// ---------------- harness").unwrap()];
        for bad in ["truth", "Truth", "patch_owners", "w.blocks", "w.items", "w.body", ".owner"] {
            assert!(!body.contains(bad), "learner side reads ground truth: {bad}");
        }
        // Behavioral: the tracker's ground-truth fields do not change the ranking.
        let mut w = World::new(2);
        let mut tr = Tracker::new();
        let (a, b) = (5 * NP + 5, 7 * NP + 7);
        tr.labels[b] = Some(0);
        tr.tracks.push(Track { frames: 1, owner: vec![0; N_OBJECTS + 1], ..Default::default() });
        let mut trace = vec![0f32; NP * NP];
        trace[a] = 5.0;
        let mut m = Mind { prev: w.frame(), trace, tr, cont: crate::l1::Contingency::new(crate::l1::NF), km: Default::default(), cx: Default::default(), look: Default::default() };
        let before = ranked(YOUNG, &m, 3 * NP + 3, &Tried::default());
        m.tr.tracks[0].owner[3] = 99;
        m.tr.cover.push((1, Some(0)));
        assert_eq!(ranked(YOUNG, &m, 3 * NP + 3, &Tried::default()), before);
    }
}
