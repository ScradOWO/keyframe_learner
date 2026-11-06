//! diag3: measurement only (ground truth used for DIAGNOSIS, never by a policy). Cell world.
//! Re-runs the L3 / L3b arms (same worlds, same action RNG, same learner calls; `episode` is mirrored with
//! extra bookkeeping) and reports: (1) stalls, (2) L3b kind over-splitting, (3) directed vs 8-neighbour contact.
//! Sanity: the contact/push columns of the first table must match the L3b README table for seeds 1-3.

use crate::l1::{self, Contingency, Mode, NP, carry, see};
use crate::l2::{self, Tracker, moving, patch_owners};
use crate::l3::{self, EPS, act_greedy_q};
use crate::l3b::{self, Kinds, code};
use crate::pixel::{ACTIONS, CELL, G, NOOP, Pos, Truth, World, neighbor};
use keyframe::model::Rng;

const TYPES: [&str; 5] = ["body", "block", "distractor", "static", "background"];
const TGT: [&str; 6] = ["body", "block", "distractor", "static item", "bg interior", "wall ring"];
const POL: [&str; 3] = ["random", "L3 instance-curious", "L3b kind-curious"];

fn cell(p: Pos) -> Pos {
    (p.0 / CELL, p.1 / CELL)
}
fn cheb(a: Pos, b: Pos) -> bool {
    a.0.abs_diff(b.0) <= 1 && a.1.abs_diff(b.1) <= 1
}
fn touching(a: Pos, b: Pos) -> bool {
    let (dx, dy) = (a.0.abs_diff(b.0), a.1.abs_diff(b.1));
    (dx <= CELL && dy < CELL) || (dy <= CELL && dx < CELL)
}

#[derive(Default)]
struct D {
    steps: usize,
    contacts: [usize; 3], // steps touching block / distractor / item (as in L3)
    pushes: usize,
    nonnoop: usize,
    blocked: usize,
    mode: [usize; 3], // pursue, explore, no target
    pursue_blocked: usize,
    pursue_selfbad: usize,
    selfbad_all: usize,
    tgt: [usize; 6],
    tgt_blocked: [usize; 6],
    sw_true: usize,
    sw_learn: usize,
    consecutive: usize,
    // stall causes on pursuing+blocked steps: [wall, item=target, item!=target, block, none][self ok, self off]
    cause: [[usize; 2]; 5],
    arrive: [[usize; 4]; 4], // by previous target true type (block, distractor, item): [arrivals, thing still in belief, target kept, thing in a blob/track holding me]
    arrive_why: [usize; 4], // static-item arrivals: [n, in no blob (merged >6 / not salient), blob has a tracked patch, item patch itself tracked]
    streaks: Vec<(usize, bool)>, // pursuit streaks on one target: (length, ended within 2 patches of target)
    brun: Vec<usize>,     // lengths of runs of consecutive blocked pursuing steps
    runs3: usize, // steps inside runs of >=3 consecutive blocked pursuing steps
    // steps touching a static item
    near: usize,
    near_mode: [usize; 3],
    near_tgt_item: usize,
    near_blocked: usize,
    near_bump: usize, // action walks into an item
    bump_item: usize, // steps (anywhere) whose action walks into an item
    // object-level contact table [block, distractor, item]: counts of (nbr8, dir, nbr8&!dir, far) and moved
    obj: [[(usize, usize); 4]; 3],
    // track-level contact by true type (tracks >= 20 frames): n_dir,k_dir,n8,k8,n_free,k_free,tracks
    tr: [[usize; 7]; 5],
    // Q2
    firstcode: [Vec<[f32; 3]>; 5],
    kind_comp: Vec<[usize; 5]>,
    dis_tracks_per_ep: usize,
    final_tracks: Vec<(usize, usize, [f32; 3])>, // (type, frames, code) for tracks >= MIN_OBS
    km: Kinds,
}

fn run_episode(seed_w: u64, policy: usize, cont: &mut Contingency, r: &mut Rng, km: &mut Kinds, d: &mut D) {
    let mut w = World::new(seed_w);
    let m = Mode::Cells;
    let (mut prev, mut trace, mut tr, mut tr8) = (w.frame(), vec![0f32; NP * NP], Tracker::new(), Tracker::new());
    let mut touch = vec![(0usize, 0usize); NP * NP];
    let curious = policy > 0;
    let (mut last_tgt, mut run) = (None::<(i8, usize)>, 0usize);
    let (mut slen, mut sd, mut last_ty) = (0usize, 0usize, 0usize);
    let md = |me: usize, q: usize| (q % NP).abs_diff(me % NP) + (q / NP).abs_diff(me / NP);
    for _ in 0..l1::EP_LEN {
        let me = l3::argmax(&trace);
        let t0 = w.truth();
        let own0 = patch_owners(&t0);
        let bl = if curious { l3::blobs(&prev) } else { Vec::new() };
        let mut of = Vec::new();
        let belief = if !curious {
            None
        } else if policy == 2 {
            let (b, o) = l3b::belief(me, &tr, &bl, km);
            of = o;
            Some(b)
        } else {
            Some(l3::belief(me, &tr, &bl, &touch))
        };
        // mirrors l3::act exactly (same RNG draws)
        let (a, mode, tq) = match &belief {
            None => (r.below(ACTIONS), 2, None),
            Some(b) => {
                let explore = r.uniform() < EPS;
                match l3::target(b).filter(|_| !explore) {
                    None => (r.below(ACTIONS), if explore { 1 } else { 2 }, None),
                    Some(t) => {
                        let q = act_greedy_q(b.me, t);
                        (q.0, 0, Some(q.1))
                    }
                }
            }
        };
        let (b0, tgt_id) = (cell(t0.body), tq.map(|q| own0[q]));
        // arrival: the previous step's target is now 4-adjacent to the body (truth). Is it still a candidate?
        if let (Some((pid, pty)), Some(b)) = (last_tgt.map(|x| (x.0, last_ty)), &belief) {
            let objs: Vec<Pos> = t0.blocks.iter().chain(&t0.distractors).chain(&t0.items).map(|&p| cell(p)).collect();
            if (1..=3).contains(&pty) && pid >= 1 && (pid as usize) <= objs.len() {
                let c = objs[pid as usize - 1];
                if c.0.abs_diff(b0.0) + c.1.abs_diff(b0.1) == 1 {
                    let ci = c.1 * NP + c.0;
                    if pty == 3 {
                        let w = &mut d.arrive_why;
                        w[0] += 1;
                        let blob = bl.iter().find(|bb| bb.contains(&ci));
                        w[1] += blob.is_none() as usize;
                        w[2] += blob.is_some_and(|bb| bb.iter().any(|&p| tr.labels[p].is_some())) as usize;
                        w[3] += tr.labels[ci].is_some() as usize;
                    }
                    let x = &mut d.arrive[pty - 1];
                    x[0] += 1;
                    x[1] += b.things.iter().any(|t| t.foot.contains(&ci)) as usize;
                    x[2] += (mode == 0 && tgt_id == Some(pid)) as usize;
                    x[3] += b.things.iter().any(|t| t.foot.contains(&ci) && t.foot.contains(&me)) as usize;
                }
            }
        }
        let aim = l3::aim(me, a);
        tr.aim = Some(aim);
        tr8.aim = None;
        let pushed = w.step(a);
        let next = w.frame();
        let vis = see(m, &prev, &next);
        let pmi: Vec<f32> = vis.sym.iter().map(|&f| cont.pmi(a, f)).collect();
        let new_trace = carry(&trace, &vis.d, &pmi);
        cont.learn(a, &vis.sym);
        for b in bl.iter().filter(|b| b.iter().all(|&p| tr.labels[p].is_none()) && aim.is_some_and(|q| b.contains(&q))) {
            touch[b[0]].0 += 1;
            touch[b[0]].1 += b.iter().any(|&p| moving(vis.d[p])) as usize;
            if policy == 2 {
                km.still = (km.still.0 + 1, km.still.1 + b.iter().any(|&p| moving(vis.d[p])) as usize);
            }
        }
        let before: Vec<(usize, usize)> = of.iter().map(|&(i, _)| (tr.tracks[i].contact, tr.tracks[i].contact_moved)).collect();
        let t1 = w.truth();
        let (own, homes) = (patch_owners(&t1), l2::homes(&t1));
        tr.step(&vis, &new_trace, me, &next, &own, &homes);
        tr8.step(&vis, &new_trace, me, &next, &own, &homes);
        if policy == 2 {
            km.learn(&of, &before, &tr.tracks);
        }
        for t in tr.tracks.iter() {
            if t.frames == 5 && !t.dead {
                let (id, _) = t.majority();
                let ty = if id < 0 { 4 } else { t0.kind(id) };
                d.firstcode[ty].push(code(t));
            }
        }
        // ---- bookkeeping (ground truth) ----
        d.steps += 1;
        d.pushes += pushed.is_some() as usize;
        for (i, v) in [&t1.blocks, &t1.distractors, &t1.items].into_iter().enumerate() {
            d.contacts[i] += v.iter().any(|&o| touching(t1.body, o)) as usize;
        }
        let b1 = cell(t1.body);
        let moved_body = b0 != b1;
        let blocked = a != NOOP && !moved_body;
        d.nonnoop += (a != NOOP) as usize;
        d.blocked += blocked as usize;
        let home = Truth::home(t0.body);
        let selfbad = !((me % NP).abs_diff(home.0) <= 1 && (me / NP).abs_diff(home.1) <= 1);
        d.selfbad_all += selfbad as usize;
        let ahead = neighbor(b0, a);
        let items: Vec<Pos> = t0.items.iter().map(|&p| cell(p)).collect();
        let blocks: Vec<Pos> = t0.blocks.iter().map(|&p| cell(p)).collect();
        let into_item = a != NOOP && items.contains(&ahead);
        d.bump_item += into_item as usize;
        // object-level contact table
        for (ti, (v0, v1)) in [(&t0.blocks, &t1.blocks), (&t0.distractors, &t1.distractors), (&t0.items, &t1.items)].into_iter().enumerate() {
            for (&p0, &p1) in v0.iter().zip(v1) {
                let (c0, mv) = (cell(p0), p0 != p1);
                let (n8, dir) = (cheb(b0, c0) && b0 != c0, a != NOOP && ahead == c0);
                let k = if dir { 1 } else if n8 { 2 } else { 3 };
                if n8 || dir {
                    d.obj[ti][0].0 += 1;
                    d.obj[ti][0].1 += mv as usize;
                }
                d.obj[ti][k].0 += 1;
                d.obj[ti][k].1 += mv as usize;
            }
        }
        // near static item
        let near_item = t1.items.iter().any(|&o| touching(t0.body, o)) || t0.items.iter().any(|&o| touching(t0.body, o));
        let tgt_ty = tq.map(|q| {
            let id = own0[q];
            let ty = if id < 0 { 4 } else { t0.kind(id) };
            let ring = { let (x, y) = (q % NP, q / NP); x == 0 || y == 0 || x == G - 1 || y == G - 1 };
            (id, if ty == 4 && ring { 5 } else { ty })
        });
        d.mode[mode] += (curious) as usize;
        if near_item {
            d.near += 1;
            d.near_mode[mode] += 1;
            d.near_tgt_item += tgt_ty.is_some_and(|t| t.1 == 3) as usize;
            d.near_blocked += blocked as usize;
            d.near_bump += into_item as usize;
        }
        if let (0, Some((id, ty))) = (mode, tgt_ty) {
            d.tgt[ty] += 1;
            d.tgt_blocked[ty] += blocked as usize;
            d.pursue_selfbad += selfbad as usize;
            d.pursue_blocked += blocked as usize;
            let q = tq.unwrap();
            if let Some((pid, pq)) = last_tgt {
                d.consecutive += 1;
                d.sw_true += (pid != id || (id < 0 && pq.abs_diff(q) > 0 && (pq % NP).abs_diff(q % NP) + (pq / NP).abs_diff(q / NP) > 2)) as usize;
                d.sw_learn += ((pq % NP).abs_diff(q % NP) + (pq / NP).abs_diff(q / NP) > 2) as usize;
            }
            let same = last_tgt.is_some_and(|(pid, pq)| pid == id && (pq % NP).abs_diff(q % NP) + (pq / NP).abs_diff(q / NP) <= 2);
            if same { slen += 1; } else { if slen > 0 { d.streaks.push((slen, sd <= 2)); } slen = 1; }
            sd = md(me, q);
            last_tgt = Some((id, q));
            last_ty = ty;
            if blocked {
                let kind = if items.contains(&ahead) {
                    if own0[ahead.1 * NP + ahead.0] == id { 1 } else { 2 }
                } else if neighbor_wall(ahead) {
                    0
                } else if blocks.contains(&ahead) {
                    3
                } else {
                    4
                };
                d.cause[kind][selfbad as usize] += 1;
                run += 1;
                d.runs3 += if run == 3 { 3 } else if run > 3 { 1 } else { 0 };
            } else {
                if run > 0 { d.brun.push(run); }
                run = 0;
            }
        } else {
            if slen > 0 { d.streaks.push((slen, sd <= 2)); slen = 0; }
            if run > 0 { d.brun.push(run); }
            last_tgt = None;
            run = 0;
        }
        (trace, prev) = (new_trace, next);
    }
    if slen > 0 { d.streaks.push((slen, false)); }
    // episode-end: tracks for Q2 / Q3
    for (i, t) in tr.tracks.iter().enumerate() {
        let (id, _) = t.majority();
        let ty = if id < 0 { 4 } else { w.truth().kind(id) };
        if t.frames >= 20 {
            let t8 = &tr8.tracks[i];
            let x = &mut d.tr[ty];
            *x = [x[0] + t.contact, x[1] + t.contact_moved, x[2] + t8.contact, x[3] + t8.contact_moved, x[4] + t.free, x[5] + t.free_moved, x[6] + 1];
        }
        if t.frames >= 5 {
            let c = code(t);
            d.final_tracks.push((ty, t.frames, c));
            if policy == 2 {
                let j = (0..km.protos.len()).min_by(|&a, &b| dist3(&km.protos[a].c, &c).total_cmp(&dist3(&km.protos[b].c, &c))).unwrap();
                while d.kind_comp.len() <= j { d.kind_comp.push([0; 5]); }
                d.kind_comp[j][ty] += 1;
            }
        }
        if t.frames >= 5 && ty == 2 {
            d.dis_tracks_per_ep += 1;
        }
    }
    if policy == 2 {
        km.consolidate(&tr.tracks);
    }
}

fn neighbor_wall((x, y): Pos) -> bool {
    x == 0 || y == 0 || x == G - 1 || y == G - 1
}

fn dist3(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

fn arm(seed: u64, policy: usize, mut cont: Contingency) -> D {
    let mut r = Rng::new(seed ^ 0x0013_A3F0);
    let (mut d, mut km) = (D::default(), Kinds::default());
    for ep in 0..25u64 {
        run_episode(2_000_000 + seed * 1000 + ep, policy, &mut cont, &mut r, &mut km, &mut d);
    }
    d.km = km;
    d
}

fn pct(a: usize, b: usize) -> String {
    format!("{:.1}%", 100.0 * a as f64 / b.max(1) as f64)
}
fn ms(v: &[f32]) -> (f32, f32) {
    let n = v.len().max(1) as f32;
    let m = v.iter().sum::<f32>() / n;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n).sqrt())
}

pub fn main(seeds: &[u64]) {
    let start = std::time::Instant::now();
    let rs: Vec<Vec<D>> = std::thread::scope(|sc| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&s| {
                sc.spawn(move || {
                    let (cont, _) = l1::train(s, Mode::Cells);
                    std::thread::scope(|sc2| {
                        let hs: Vec<_> = (0..3).map(|p| { let c = cont.clone(); sc2.spawn(move || arm(s, p, c)) }).collect();
                        hs.into_iter().map(|h| h.join().unwrap()).collect()
                    })
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("diag3, cells, seeds {seeds:?}; directed contact; counts pooled over seeds. Ground truth used for diagnosis only.");
    let pool = |p: usize| rs.iter().map(|r| &r[p]).collect::<Vec<_>>();
    let sum = |p: usize, f: &dyn Fn(&D) -> usize| pool(p).iter().map(|d| f(d)).sum::<usize>();

    println!("\n## 0 sanity (should match the L3b README table): contacts/1000 block, distractor, static; pushes/1000");
    for (p, n) in POL.iter().enumerate() {
        let s = sum(p, &|d| d.steps) as f64 / 1000.0;
        println!("{n}: {:.0} {:.0} {:.0}; {:.1}", sum(p, &|d| d.contacts[0]) as f64 / s, sum(p, &|d| d.contacts[1]) as f64 / s, sum(p, &|d| d.contacts[2]) as f64 / s, sum(p, &|d| d.pushes) as f64 / s);
    }

    println!("\n## 1a stall summary (per policy, pooled)\n| policy | steps | blocked/non-noop | pursuing | exploring | no target | pursuing & blocked | self off>1 patch (all steps) | self off while pursuing | target switches/100 steps (true id) | (learner view, jump>2 patches) | steps in blocked runs>=3 | bump-into-item steps/1000 | near-item steps/1000 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (p, n) in POL.iter().enumerate() {
        let st = sum(p, &|d| d.steps);
        let pu = sum(p, &|d| d.mode[0]);
        println!("| {n} | {st} | {} | {} | {} | {} | {} | {} | {} | {:.1} | {:.1} | {} | {:.1} | {:.0} |", pct(sum(p, &|d| d.blocked), sum(p, &|d| d.nonnoop)), pct(pu, st), pct(sum(p, &|d| d.mode[1]), st), pct(sum(p, &|d| d.mode[2]), st), pct(sum(p, &|d| d.pursue_blocked), pu), pct(sum(p, &|d| d.selfbad_all), st), pct(sum(p, &|d| d.pursue_selfbad), pu), 100.0 * sum(p, &|d| d.sw_true) as f64 / st as f64, 100.0 * sum(p, &|d| d.sw_learn) as f64 / st as f64, pct(sum(p, &|d| d.runs3), pu), 1000.0 * sum(p, &|d| d.bump_item) as f64 / st as f64, 1000.0 * sum(p, &|d| d.near) as f64 / st as f64);
    }
    println!("\n## 1a2 pursuit dynamics\n| policy | streaks | mean streak len | median | steps in streaks <=3 | streaks ending within 2 patches of target | blocked runs | mean blocked run | max |\n|---|---|---|---|---|---|---|---|---|");
    for (p, n) in POL.iter().enumerate().skip(1) {
        let mut st: Vec<(usize, bool)> = pool(p).iter().flat_map(|d| d.streaks.iter().copied()).collect();
        st.sort();
        let tot: usize = st.iter().map(|x| x.0).sum();
        let short: usize = st.iter().filter(|x| x.0 <= 3).map(|x| x.0).sum();
        let br: Vec<usize> = pool(p).iter().flat_map(|d| d.brun.iter().copied()).collect();
        println!("| {n} | {} | {:.1} | {} | {} | {} | {} | {:.1} | {} |", st.len(), tot as f64 / st.len().max(1) as f64, st[st.len() / 2].0, pct(short, tot), pct(st.iter().filter(|x| x.1).count(), st.len()), br.len(), br.iter().sum::<usize>() as f64 / br.len().max(1) as f64, br.iter().max().unwrap_or(&0));
    }
    println!("\n## 1a3 arrival: previous target is now 4-adjacent to the body. By its true type\n| policy | type | arrivals | still a candidate | merged with body (candidate whose footprint holds me) | kept as target |\n|---|---|---|---|---|---|");
    for (p, n) in POL.iter().enumerate().skip(1) {
        for (i, t) in ["block", "distractor", "static item"].iter().enumerate() {
            let g = |k: usize| sum(p, &|d| d.arrive[i][k]);
            println!("| {n} | {t} | {} | {} | {} | {} |", g(0), pct(g(1), g(0)), pct(g(3), g(0)), pct(g(2), g(0)));
        }
    }
    for p in [1usize, 2] {
        let g = |k: usize| sum(p, &|d| d.arrive_why[k]);
        println!("static-item arrivals ({}): {} ; item in no blob {} ; blob holds a tracked patch {} ; item patch itself tracked {}", POL[p], g(0), pct(g(1), g(0)), pct(g(2), g(0)), pct(g(3), g(0)));
    }
    println!("\n## 1b what the pursued target truly is (nearest footprint patch owner), and blocked share per target type\n| policy | {} |\n|---|---|---|---|---|---|---|", TGT.join(" | "));
    for (p, n) in POL.iter().enumerate().skip(1) {
        let pu = sum(p, &|d| d.mode[0]);
        let c: Vec<String> = (0..6).map(|i| format!("{} (blk {})", pct(sum(p, &|d| d.tgt[i]), pu), pct(sum(p, &|d| d.tgt_blocked[i]), sum(p, &|d| d.tgt[i])))).collect();
        println!("| {n} | {} |", c.join(" | "));
    }
    println!("\n## 1c stall causes: pursuing & blocked steps, by physical blocker x self-estimate (ok / off)\n| policy | n | wall | item = target | item != target | block (push failed) | none/other |\n|---|---|---|---|---|---|---|");
    for (p, n) in POL.iter().enumerate().skip(1) {
        let tot = sum(p, &|d| d.pursue_blocked);
        let c: Vec<String> = (0..5).map(|i| format!("{}+{}", sum(p, &|d| d.cause[i][0]), sum(p, &|d| d.cause[i][1]))).collect();
        println!("| {n} | {tot} | {} |", c.join(" | "));
    }
    println!("\n## 1d steps next to a static item: what the policy is doing\n| policy | near-item steps | pursuing | exploring | no target | target is a static item | blocked | action bumps item |\n|---|---|---|---|---|---|---|---|");
    for (p, n) in POL.iter().enumerate() {
        let nr = sum(p, &|d| d.near);
        println!("| {n} | {nr} | {} | {} | {} | {} | {} | {} |", pct(sum(p, &|d| d.near_mode[0]), nr), pct(sum(p, &|d| d.near_mode[1]), nr), pct(sum(p, &|d| d.near_mode[2]), nr), pct(sum(p, &|d| d.near_tgt_item), nr), pct(sum(p, &|d| d.near_blocked), nr), pct(sum(p, &|d| d.near_bump), nr));
    }
    println!("(random: modes are n/a, all counted as 'no target' column)");

    println!("\n## 2 L3b kinds at end (per seed): centroid [trace/3, moving, P(move|free)], contacts k/n, track composition at episode ends [body block dist static bg]");
    for (s, r) in seeds.iter().zip(&rs) {
        let d = &r[2];
        for (j, p) in d.km.protos.iter().enumerate() {
            println!("seed {s} kind {j}: [{:.2} {:.2} {:.2}] contacts {}/{} absorbed {} comp {:?}", p.c[0], p.c[1], p.c[2], p.k, p.n, p.tracks, d.kind_comp.get(j).copied().unwrap_or([0; 5]));
        }
        let dis: Vec<usize> = (0..d.km.protos.len()).filter(|&j| { let c = d.kind_comp.get(j).copied().unwrap_or([0; 5]); c[2] * 2 > c.iter().sum::<usize>() }).collect();
        let mut ds = Vec::new();
        for (a, &i) in dis.iter().enumerate() { for &j in &dis[a + 1..] { ds.push(dist3(&d.km.protos[i].c, &d.km.protos[j].c)); } }
        ds.sort_by(f32::total_cmp);
        println!("seed {s}: distractor-majority kinds {dis:?}; pairwise centroid distances sorted {:?} (RADIUS {})", ds.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>(), 0.3);
    }
    println!("\nCode at first assignment (frames==5), per true type, pooled over seeds & policy L3b: mean (sd) of [trace/3, moving, P(move|free)]");
    for ty in 0..5 {
        let v: Vec<[f32; 3]> = pool(2).iter().flat_map(|d| d.firstcode[ty].iter().copied()).collect();
        let c: Vec<String> = (0..3).map(|i| { let (m, s) = ms(&v.iter().map(|x| x[i]).collect::<Vec<_>>()); format!("{m:.2} ({s:.2})") }).collect();
        println!("{:11} n={:4}: {}", TYPES[ty], v.len(), c.join("  "));
    }
    println!("\nDistractor tracks at episode end, code spread by lifetime (pooled, L3b arm); within-bucket mean (sd). Binomial sd of a 0.8-rate over n frames = sqrt(.16/n)");
    for (lo, hi) in [(5, 10), (10, 20), (20, 50), (50, 201)] {
        let v: Vec<[f32; 3]> = pool(2).iter().flat_map(|d| d.final_tracks.iter().filter(|t| t.0 == 2 && t.1 >= lo && t.1 < hi).map(|t| t.2)).collect();
        let c: Vec<String> = (0..3).map(|i| { let (m, s) = ms(&v.iter().map(|x| x[i]).collect::<Vec<_>>()); format!("{m:.2} ({s:.2})") }).collect();
        println!("frames {lo}-{}: n={:3}: {}", hi - 1, v.len(), c.join("  "));
    }
    let nd: usize = sum(2, &|d| d.dis_tracks_per_ep);
    println!("distractor tracks (>=5 frames) per episode: {:.1} (true distractors per world: 3)", nd as f64 / (25 * seeds.len()) as f64);
    for ty in 0..5 {
        let v: Vec<[f32; 3]> = pool(2).iter().flat_map(|d| d.final_tracks.iter().filter(|t| t.0 == ty).map(|t| t.2)).collect();
        let c: Vec<String> = (0..3).map(|i| { let (m, s) = ms(&v.iter().map(|x| x[i]).collect::<Vec<_>>()); format!("{m:.2} ({s:.2})") }).collect();
        println!("final code {:11} n={:4}: {}", TYPES[ty], v.len(), c.join("  "));
    }
    let v: Vec<[f32; 3]> = pool(2).iter().flat_map(|d| d.final_tracks.iter().filter(|t| t.0 == 2).map(|t| t.2)).collect();
    if !v.is_empty() {
        let c: [f32; 3] = [0, 1, 2].map(|i| v.iter().map(|x| x[i]).sum::<f32>() / v.len() as f32);
        let w = v.iter().filter(|x| dist3(x, &c) <= l3b_radius()).count();
        println!("distractor tracks within RADIUS of the distractor mean code: {}", pct(w, v.len()));
    }

    println!("\n## 3 track-level contact outcome by true type (tracks >=20 frames, pooled over seeds): P(move|directed), P(move|8-neighbour), P(move|free)\n| policy | type | tracks | directed n | P(move|directed) | 8-nbr n | P(move|8-nbr) | P(move|free) |\n|---|---|---|---|---|---|---|---|");
    for (p, n) in POL.iter().enumerate() {
        for ty in 0..5 {
            let g = |i: usize| sum(p, &|d| d.tr[ty][i]);
            let r = |k: usize, n: usize| format!("{:.2}", k as f64 / n.max(1) as f64);
            println!("| {n} | {} | {} | {} | {} | {} | {} | {} |", TYPES[ty], g(6), g(0), r(g(1), g(0)), g(2), r(g(3), g(2)), r(g(5), g(4)));
        }
    }
    println!("\n## 3b object-level (ground truth) P(object moved this step | relation to body), random and L3b policies\n| policy | type | P(moved | dir: body walks into it) | n | P(moved | 8-nbr, not walking in) | n | P(moved | far) | n | share of 8-nbr steps that are directed |\n|---|---|---|---|---|---|---|---|---|");
    for p in [0usize, 2] {
        for (ti, t) in ["block", "distractor", "static item"].iter().enumerate() {
            let g = |k: usize| (sum(p, &|d| d.obj[ti][k].1), sum(p, &|d| d.obj[ti][k].0));
            let f = |x: (usize, usize)| format!("{:.2} | {}", x.0 as f64 / x.1.max(1) as f64, x.1);
            println!("| {} | {t} | {} | {} | {} | {:.2} |", POL[p], f(g(1)), f(g(2)), f(g(3)), g(1).1 as f64 / g(0).1.max(1) as f64);
        }
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

fn l3b_radius() -> f32 {
    0.3
}
