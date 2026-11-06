//! Perception v2 (subpixel world), learner state only.
//!
//! 1. Self appearance from contingency (`Look`). The body's look is re-randomized every episode, so it is learned
//!    online, per episode: when L1's trace is confident about "me" (its argmax beats every patch outside its 3x3
//!    neighbourhood by at least CONF bits, `l3c::margin`), the colors of that patch's pixels (brightness-normalized,
//!    BINS^3 bins) are added to a self histogram. Nothing else ever updates it. "Me" is then the patch maximizing
//!    trace bits + ALPHA * appearance, where appearance(p) = the best mean per-pixel log-likelihood ratio
//!    log2 p(color | self) / p(color | this frame), over the 4x4 pixel windows whose center lies in patch p
//!    (objects sit at any pixel). Before MIN_CONF confident frames, "me" is the trace argmax as before.
//! 2. Still-object segmentation without a size cap (`segments`). Salient patches (`l3::salient`) that the caller
//!    keeps (the view's outer ring is excluded as before, L4's room prior), dilated by one patch, are the region.
//!    Inside it, 2x2-pixel cells far from the frame's median color are foreground; 4-neighbour foreground cells of
//!    similar color are joined (union-find). Each component of at least MIN_CELLS cells is one object; its footprint
//!    is the patches its cells lie in. Two touching things of different color become two objects.
//!
//! Evaluation (`main`, `percept [dev|new]`): the L1b protocol (subpixel world, vote vision, 20k random training
//! steps, 2k test steps in fresh worlds) on seeds 1-3 (dev, all settings fixed there) or 46-48 (new, run once).
//! A: self found within 1 patch, old trace argmax (L1b, same RNG draws) vs v2. B: still blocks (did not move this
//! step): recall (home patch in some segment's footprint; old = L5c's still blob, <= MAX_THING patches), own
//! segment (a segment where this block is the majority object with >= 75% of the object pixels), and purity
//! (majority object share of a segment's object pixels). Ground truth is used for scoring only.

use crate::l1::{self, Mode, NP, P, normalized};
use crate::l3::{argmax, salient};
use crate::l3c::margin;
use crate::pixel::PX;

pub const CONF: f32 = 1.0; // trace margin, bits, for a confident frame (dev)
pub const ALPHA: f32 = 0.5; // weight of appearance bits against trace bits (dev)
const MIN_CONF: usize = 3; // confident frames before appearance is used
const BINS: usize = 6; // per channel, normalized color in [0, BINS * BW)
const BW: f32 = 0.4;
const NB: usize = BINS * BINS * BINS;
pub const SAL_C: f32 = 0.4; // a 2x2 cell is foreground if its mean normalized color is this far from the median (dev)
pub const TAU: f32 = 0.5; // neighbouring foreground cells join if their colors are closer than this (dev)
const MIN_CELLS: usize = 2;
const NC: usize = PX / 2; // cells per side

fn bin(f: &[f32], i: usize) -> usize {
    let q = |c: usize| ((f[i * 3 + c] / BW) as usize).min(BINS - 1);
    q(0) + BINS * (q(1) + BINS * q(2))
}

/// This episode's self appearance: a color histogram of confident "me" patches. Learner state only.
#[derive(Clone, Debug, Default)]
pub struct Look {
    hist: Vec<f32>,
    pub n: usize, // confident frames learned from
}

impl Look {
    /// Learns from `frame` iff the trace is confident about "me". Returns whether it learned.
    pub fn update(&mut self, trace: &[f32], frame: &[f32]) -> bool {
        let me = argmax(trace);
        if margin(trace, me) < CONF {
            return false;
        }
        let f = normalized(frame);
        self.hist.resize(NB, 0.0);
        for y in 0..P {
            for x in 0..P {
                self.hist[bin(&f, (me / NP * P + y) * PX + me % NP * P + x)] += 1.0;
            }
        }
        self.n += 1;
        true
    }

    /// Per patch: best mean log2 p(color | self) / p(color | frame) over 4x4 windows centered in it.
    pub fn appearance(&self, frame: &[f32]) -> Vec<f32> {
        let f = normalized(frame);
        let bins: Vec<usize> = (0..PX * PX).map(|i| bin(&f, i)).collect();
        let mut hf = vec![0f32; NB];
        bins.iter().for_each(|&b| hf[b] += 1.0);
        let ns: f32 = self.hist.iter().sum();
        let llr: Vec<f32> = (0..NB).map(|b| ((self.hist[b] + 1.0) / (ns + NB as f32)).log2() - ((hf[b] + 1.0) / ((PX * PX + NB) as f32)).log2()).collect();
        let mut app = vec![f32::MIN; NP * NP];
        for y in 0..=PX - P {
            for x in 0..=PX - P {
                let s: f32 = (0..P * P).map(|k| llr[bins[(y + k / P) * PX + x + k % P]]).sum::<f32>() / (P * P) as f32;
                let p = ((y + P / 2) / P).min(NP - 1) * NP + ((x + P / 2) / P).min(NP - 1);
                app[p] = app[p].max(s);
            }
        }
        app
    }

    /// "Me": trace argmax until MIN_CONF confident frames, then argmax of trace + ALPHA * appearance.
    pub fn me(&self, trace: &[f32], frame: &[f32]) -> usize {
        if self.n < MIN_CONF {
            return argmax(trace);
        }
        let app = self.appearance(frame);
        argmax(&(0..NP * NP).map(|p| trace[p] + ALPHA * app[p]).collect::<Vec<_>>())
    }
}

/// One segmented object: 2x2-pixel cells (index cy * NC + cx) and the patches they lie in.
#[derive(Clone, Debug)]
pub struct Seg {
    pub cells: Vec<usize>,
    pub foot: Vec<usize>,
}

fn find(u: &mut [usize], mut i: usize) -> usize {
    while u[i] != i {
        u[i] = u[u[i]];
        i = u[i];
    }
    i
}

/// Objects inside the salient patches that `keep` allows (dilated by one kept patch), split by color.
pub fn segments(frame: &[f32], keep: impl Fn(usize) -> bool) -> Vec<Seg> {
    let f = normalized(frame);
    let sal = salient(frame);
    let region: Vec<bool> = (0..NP * NP)
        .map(|p| keep(p) && (0..9).any(|k| {
            let (x, y) = ((p % NP + k % 3) as isize - 1, (p / NP + k / 3) as isize - 1);
            x >= 0 && y >= 0 && x < NP as isize && y < NP as isize && sal[y as usize * NP + x as usize]
        }))
        .collect();
    let col: Vec<[f32; 3]> = (0..NC * NC)
        .map(|c| {
            let mut m = [0f32; 3];
            for k in 0..4 {
                let i = ((c / NC * 2 + k / 2) * PX + c % NC * 2 + k % 2) * 3;
                (0..3).for_each(|ch| m[ch] += f[i + ch] / 4.0);
            }
            m
        })
        .collect();
    let med: Vec<f32> = (0..3)
        .map(|ch| {
            let mut v: Vec<f32> = col.iter().map(|m| m[ch]).collect();
            v.sort_by(f32::total_cmp);
            v[v.len() / 2]
        })
        .collect();
    let d = |a: &[f32], b: &[f32]| (0..3).map(|ch| (a[ch] - b[ch]).powi(2)).sum::<f32>().sqrt();
    let patch = |c: usize| c / NC / 2 * NP + c % NC / 2;
    let fg: Vec<bool> = (0..NC * NC).map(|c| region[patch(c)] && d(&col[c], &med) > SAL_C).collect();
    let mut u: Vec<usize> = (0..NC * NC).collect();
    for c in (0..NC * NC).filter(|&c| fg[c]) {
        for n in [c + 1, c + NC] {
            if (n == c + 1 && c % NC == NC - 1) || n >= NC * NC || !fg[n] || d(&col[c], &col[n]) >= TAU {
                continue;
            }
            let (a, b) = (find(&mut u, c), find(&mut u, n));
            u[a] = b;
        }
    }
    let mut by = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for c in (0..NC * NC).filter(|&c| fg[c]) {
        let r = find(&mut u, c);
        by.entry(r).or_default().push(c);
    }
    by.into_values()
        .filter(|cs| cs.len() >= MIN_CELLS)
        .map(|cells| {
            let mut foot: Vec<usize> = cells.iter().map(|&c| patch(c)).collect();
            foot.sort();
            foot.dedup();
            Seg { cells, foot }
        })
        .collect()
}

pub fn ring(p: usize) -> bool {
    p % NP == 0 || p / NP == 0 || p % NP == NP - 1 || p / NP == NP - 1
}

/// L5c with perception v2: the goal patch lies in a segmented object, counting neither the outer ring, nor my body,
/// nor tracked patches. No size cap.
pub fn still_object(obj: usize, own: &[bool], tr: &crate::l2::Tracker, prev: &[f32]) -> bool {
    segments(prev, |p| !ring(p) && !own[p] && tr.labels[p].is_none()).iter().any(|s| s.foot.contains(&obj))
}

/// Replays a world's actions and re-runs the learner's own perception from `cont` (its counts before that
/// episode), learning this episode's `Look` exactly as it would have online. Returns the look and the final trace.
pub(crate) fn look_from_replay<W: crate::l5::Arena>(ws: u64, acts: &[usize], mut cont: l1::Contingency) -> (Look, Vec<f32>) {
    let (mut w, mut look) = (W::make(ws), Look::default());
    let (mut prev, mut trace) = (w.frame(), vec![0f32; NP * NP]);
    for &a in acts {
        w.step(a);
        let next = w.frame();
        let vis = l1::see(crate::l5::mode::<W>(), &prev, &next);
        let pmi: Vec<f32> = vis.sym.iter().map(|&f| cont.pmi(a, f)).collect();
        trace = l1::carry(&trace, &vis.d, &pmi);
        cont.learn(a, &vis.sym);
        look.update(&trace, &next);
        prev = next;
    }
    (look, trace)
}

// ---------------- evaluation (ground truth, scoring only) ----------------

use crate::pixel::{NOOP, Truth};
use crate::stats;

#[derive(Default, Clone)]
struct Acc {
    frames: usize,
    hit: [usize; 2], // old trace, v2
    conf: usize,     // frames the look learned on
    conf_ok: usize,  // ... where the trace argmax was within 1 patch of the body
    blocks: usize,   // still-block instances
    recall: [usize; 2],
    own: [usize; 2],
    pur: [(f64, usize); 2],
}

fn near(p: usize, h: (usize, usize)) -> bool {
    (p % NP).abs_diff(h.0) <= 1 && (p / NP).abs_diff(h.1) <= 1
}

/// Scores segments given as pixel sets: purity per segment, and per still block recall / own segment.
fn score_segs(segs: &[(Vec<usize>, Vec<usize>)], ids: &[i8], still: &[(i8, usize)], acc: &mut Acc, k: usize) {
    let mut major = Vec::new(); // (majority object id, its share of object pixels)
    for (px, _) in segs {
        let mut cnt = std::collections::BTreeMap::<i8, usize>::new();
        px.iter().filter(|&&i| ids[i] >= 0).for_each(|&i| *cnt.entry(ids[i]).or_default() += 1);
        let tot: usize = cnt.values().sum();
        let best = cnt.iter().max_by_key(|x| *x.1).map(|(&id, &n)| (id, n as f64 / tot.max(1) as f64));
        if let Some((_, s)) = best {
            acc.pur[k].0 += s;
            acc.pur[k].1 += 1;
        }
        major.push(best);
    }
    for &(id, home) in still {
        acc.recall[k] += segs.iter().any(|(_, foot)| foot.contains(&home)) as usize;
        acc.own[k] += segs.iter().zip(&major).any(|((_, foot), m)| foot.contains(&home) && m.is_some_and(|(i, s)| i == id && s >= 0.75)) as usize;
    }
}

fn run(seed: u64) -> Acc {
    let m = Mode::Sub { vote: true, coarse: false };
    let (mut cont, mut r) = l1::train(seed, m);
    let mut acc = Acc::default();
    for s in l1::test_seeds(seed) {
        let mut look = Look::default();
        l1::episode_in(s, m, &mut cont, &mut r, |st, r| {
            // learner side: the look learns every frame (confident ones only); "me" is estimated on every frame
            let before_n = look.n;
            let learned = look.update(st.trace, st.next);
            assert_eq!(look.n, before_n + learned as usize);
            if st.a == NOOP {
                return;
            }
            let body = Truth::home(st.after.body);
            let old = l1::argmax(st.trace, r);
            (0..4).for_each(|_| { r.below(2); }); // the other four L1b methods' draws, so actions match L1b exactly
            acc.frames += 1;
            acc.hit[0] += near(old, body) as usize;
            acc.hit[1] += near(look.me(st.trace, st.next), body) as usize;
            if learned {
                acc.conf += 1;
                acc.conf_ok += near(argmax(st.trace), body) as usize;
            }
            // B: still blocks, segments over the whole view minus the ring
            let ids = st.after.ids();
            let still: Vec<(i8, usize)> = (0..st.after.blocks.len()).filter(|&i| st.after.blocks[i] == st.before.blocks[i]).map(|i| {
                let h = Truth::home(st.after.blocks[i]);
                (i as i8 + 1, h.1 * NP + h.0)
            }).collect();
            acc.blocks += still.len();
            let pix = |ps: &[usize]| ps.iter().flat_map(|&p| (0..P * P).map(move |k| (p / NP * P + k / P) * PX + p % NP * P + k % P)).collect::<Vec<_>>();
            let old_segs: Vec<(Vec<usize>, Vec<usize>)> = old_blobs(st.next).into_iter().map(|b| (pix(&b), b)).collect();
            score_segs(&old_segs, &ids, &still, &mut acc, 0);
            let v2: Vec<(Vec<usize>, Vec<usize>)> = segments(st.next, |p| !ring(p)).into_iter().map(|s| {
                let px = s.cells.iter().flat_map(|&c| (0..4).map(move |k| (c / NC * 2 + k / 2) * PX + c % NC * 2 + k % 2)).collect();
                (px, s.foot)
            }).collect();
            score_segs(&v2, &ids, &still, &mut acc, 1);
        });
    }
    acc
}

/// L5c's still blobs (`l5c::still_object` with no body or tracks removed): 4-connected salient non-ring patches, <= MAX_THING.
fn old_blobs(frame: &[f32]) -> Vec<Vec<usize>> {
    let sal = salient(frame);
    let ok = |p: usize| sal[p] && !ring(p);
    let mut seen = vec![false; NP * NP];
    let mut out = Vec::new();
    for p0 in (0..NP * NP).filter(|&p| ok(p)) {
        if seen[p0] {
            continue;
        }
        let (mut b, mut stack) = (vec![], vec![p0]);
        seen[p0] = true;
        while let Some(p) = stack.pop() {
            b.push(p);
            for d in [(0, -1), (0, 1), (-1, 0), (1, 0)] {
                if let Some(q) = crate::l5::shift(p, d).filter(|&q| ok(q) && !seen[q]) {
                    seen[q] = true;
                    stack.push(q);
                }
            }
        }
        if b.len() <= crate::l3::MAX_THING {
            out.push(b);
        }
    }
    out
}

fn pct(a: usize, b: usize) -> f32 {
    100.0 * a as f32 / b.max(1) as f32
}

pub fn main(new: bool) {
    let start = std::time::Instant::now();
    let seeds: Vec<u64> = if new { vec![46, 47, 48] } else { vec![1, 2, 3] };
    let rs: Vec<Acc> = std::thread::scope(|sc| seeds.iter().map(|&s| sc.spawn(move || run(s))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
    let sum = |f: &dyn Fn(&Acc) -> usize| rs.iter().map(f).sum::<usize>();
    let per = |f: &dyn Fn(&Acc) -> f32| stats(&rs.iter().map(f).collect::<Vec<_>>());
    println!("Perception v2, subpixel world, L1b protocol, seeds {seeds:?}. CONF = {CONF} bits, ALPHA = {ALPHA}, MIN_CONF = {MIN_CONF}, {BINS}^3 color bins; segmentation SAL_C = {SAL_C}, TAU = {TAU}, MIN_CELLS = {MIN_CELLS}.");
    let n = sum(&|a| a.frames);
    println!("\nA: self found (within 1 patch), {n} scored frames\n| method | pooled | per seed, mean [min,max] |\n|---|---|---|");
    for (k, name) in ["old: controllability trace (L1b)", "v2: trace + learned self appearance"].iter().enumerate() {
        println!("| {name} | {:.1}% | {} |", pct(sum(&|a| a.hit[k]), n), per(&|a| pct(a.hit[k], a.frames)));
    }
    let gain = pct(sum(&|a| a.hit[1]), n) - pct(sum(&|a| a.hit[0]), n);
    println!("confident frames (look learns): {:.1}% of scored frames; trace argmax right on those: {:.1}%", pct(sum(&|a| a.conf), n), pct(sum(&|a| a.conf_ok), sum(&|a| a.conf)));
    println!("A win (v2 >= old + 5 points): {} ({gain:+.1} points)", gain >= 5.0);
    let nb = sum(&|a| a.blocks);
    println!("\nB: still-block segmentation, {nb} still-block instances (whole view minus the ring; body not removed)\n| segmenter | recall | own segment | purity |\n|---|---|---|---|");
    for (k, name) in ["old: salient blob <= 6 patches", "v2: color components in salient regions"].iter().enumerate() {
        let (ps, pn) = rs.iter().fold((0.0, 0), |x, a| (x.0 + a.pur[k].0, x.1 + a.pur[k].1));
        println!("| {name} | {:.1}% | {:.1}% | {:.1}% |", pct(sum(&|a| a.recall[k]), nb), pct(sum(&|a| a.own[k]), nb), 100.0 * ps / pn.max(1) as f64);
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::FRAME;
    use keyframe::model::Rng;

    fn frame(r: &mut Rng, objs: &[((usize, usize), [f32; 3])]) -> Vec<f32> {
        let mut f: Vec<f32> = (0..FRAME).map(|i| [0.5, 0.45, 0.4][i % 3] + 0.1 * (r.uniform() - 0.5)).collect();
        for &((ox, oy), c) in objs {
            for y in oy..oy + 4 {
                for x in ox..ox + 4 {
                    f[(y * PX + x) * 3..(y * PX + x) * 3 + 3].copy_from_slice(&c);
                }
            }
        }
        f
    }

    #[test]
    fn look_updates_only_on_confident_frames() {
        let mut r = Rng::new(1);
        let f = frame(&mut r, &[((21, 21), [0.9, 0.1, 0.1])]);
        let mut look = Look::default();
        let mut trace = vec![0f32; NP * NP];
        trace[5 * NP + 5] = 1.0;
        trace[9 * NP + 9] = 0.6; // margin 0.4 < CONF
        for _ in 0..5 {
            assert!(!look.update(&trace, &f));
        }
        assert_eq!((look.n, look.hist.iter().sum::<f32>()), (0, 0.0), "nothing learned without confidence");
        assert_eq!(look.me(&trace, &f), 5 * NP + 5, "plain trace argmax before MIN_CONF");
        trace[9 * NP + 9] = 0.0;
        trace[5 * NP + 6] = 0.9; // a neighbour does not count against the margin
        for _ in 0..MIN_CONF {
            assert!(look.update(&trace, &f));
        }
        assert_eq!((look.n, look.hist.iter().sum::<f32>()), (MIN_CONF, (MIN_CONF * P * P) as f32));
        // the body moved far away; a weak, wrong trace is overruled by its learned look
        let g = frame(&mut r, &[((33, 13), [0.9, 0.1, 0.1])]);
        let mut weak = vec![0f32; NP * NP];
        weak[9 * NP + 2] = 0.3;
        assert_eq!(look.me(&weak, &g), Truth::home((33, 13)).1 * NP + Truth::home((33, 13)).0);
    }

    #[test]
    fn color_components_split_two_touching_differently_colored_objects() {
        let mut r = Rng::new(2);
        // a red and a blue thing side by side, straddling patches; L5c's blobs see one blob
        let f = frame(&mut r, &[((18, 22), [0.9, 0.1, 0.1]), ((22, 22), [0.1, 0.1, 0.9])]);
        let segs = segments(&f, |p| !ring(p));
        assert_eq!(segs.len(), 2, "{segs:?}");
        let blobs = crate::l3::blobs(&f);
        assert_eq!(blobs.len(), 1, "the old blob merges them: {blobs:?}");
        let (a, b) = (Truth::home((18, 22)), Truth::home((22, 22)));
        assert!(segs.iter().any(|s| s.foot.contains(&(a.1 * NP + a.0))) && segs.iter().any(|s| s.foot.contains(&(b.1 * NP + b.0))));
        for s in &segs {
            let xs: Vec<usize> = s.cells.iter().map(|&c| c % NC * 2).collect();
            assert!(xs.iter().all(|&x| x < 22) || xs.iter().all(|&x| x >= 22), "each segment is one color: {xs:?}");
        }
        // the same color touching stays one object; the ring is never a thing
        assert_eq!(segments(&frame(&mut r, &[((18, 22), [0.9, 0.1, 0.1]), ((22, 22), [0.9, 0.1, 0.1])]), |p| !ring(p)).len(), 1);
        assert!(segments(&frame(&mut r, &[((0, 20), [0.9, 0.1, 0.1])]), |p| !ring(p)).is_empty());
    }

    #[test]
    fn perception_v2_uses_learner_state_only() {
        let src = include_str!("percept.rs");
        let body = &src[..src.find("// ---------------- evaluation").unwrap()];
        assert!(!body.contains("World") && !body.contains("Truth") && !body.contains("truth("), "learner-side code reads no ground truth");
    }
}
