//! `arc deep [eval]`: tests the v3 prediction "library learning pays once wake
//! solves longer programs". Deep wake is depth-4 search in learned-prior order
//! under a node budget; v3's MDL-gated sleep then runs on its solved programs.
//!
//! train: cross-fitted. Task i searches under a prior fit on the other folds'
//!        v2 programs; fold f's library is built from the other folds' programs.
//! eval:  rebuilds the same training wake, builds the library on all 400 training
//!        tasks, then scores v2 (depth 3) vs deep vs deep + library once.
//!
//! Env: ARC_DEEP_NODES (default 300000, about 5 s per task), ARC_DEEP_MS (default 5000), ARC_THREADS.

use super::sleep::{cfg, wake, Cfg, MAX_NEW};
use super::{env, load, pct, solves, Res, FOLDS};
use arc::dsl::{all_ops, prior_order, search_ops, Budget, Op, Prior, Program, MAX_DEPTH};
use arc::library::{sleep as compress, Library};
use arc::Task;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DEPTH: usize = 4;
/// Safety cap for node-budget runs; tasks that hit it are reported.
const CAP_S: u64 = 30;

/// Search `idx` of `tasks` in parallel, task i under `cfgs[which(i)]`.
fn run(tasks: &[Task], idx: &[usize], cfgs: &[Cfg], which: impl Fn(usize) -> usize + Sync, depth: usize, b: Budget) -> Vec<Res> {
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<Option<Res>>> = idx.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..env("ARC_THREADS", 6) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= idx.len() {
                    break;
                }
                let t = &tasks[idx[k]];
                let c = &cfgs[which(idx[k])];
                let tests: Vec<_> = t.test.iter().map(|p| p.0.clone()).collect();
                let r = search_ops(&t.train, &tests, &c.prior, &c.ops, depth, &b);
                *out[k].lock().unwrap() = Some(Res { found: r.found, found_at: r.found_at, secs: r.secs, nodes: r.nodes, first_hit: r.first_hit });
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

/// Fewest-bits correct (flattened) program per task, pooled over runs.
fn progs(tasks: &[Task], runs: &[&[Res]]) -> Vec<Option<Program>> {
    (0..tasks.len())
        .map(|i| {
            let mut b = None;
            wake(&tasks[i], &runs.iter().map(|r| &r[i]).collect::<Vec<_>>(), &mut b);
            b
        })
        .collect()
}

fn chain(p: &Program) -> Vec<&Op> {
    p.ops.iter().filter(|o| !matches!(o, Op::Recolor(..) | Op::Local(_) | Op::Stamp(_))).collect()
}

/// "chain length 0..=4 counts; concrete 2-3-op chains in >= 3 programs (family-level)".
fn shape(ps: &[Option<Program>]) -> String {
    let mut len = [0usize; DEPTH + 1];
    let (mut conc, mut fam): (HashMap<String, usize>, HashMap<String, usize>) = Default::default();
    for p in ps.iter().flatten() {
        let c = chain(p);
        len[c.len().min(DEPTH)] += 1;
        let mut seen = std::collections::HashSet::new();
        for k in 2..=3 {
            for w in c.windows(k) {
                let ck = format!("{w:?}");
                let fk = format!("{:?}", w.iter().map(|o| o.family()).collect::<Vec<_>>());
                if seen.insert(ck.clone()) {
                    *conc.entry(ck).or_default() += 1;
                }
                if seen.insert(fk.clone()) {
                    *fam.entry(fk).or_default() += 1;
                }
            }
        }
    }
    let n3 = |m: &HashMap<String, usize>| m.values().filter(|&&v| v >= 3).count();
    let n2 = |m: &HashMap<String, usize>| m.values().filter(|&&v| v >= 2).count();
    format!("lengths 0/1/2/3/4: {len:?}; 2-3-op chains in >=3 programs: {} concrete, {} family-level (>=2: {} / {})", n3(&conc), n3(&fam), n2(&conc), n2(&fam))
}

/// Coverage / accuracy at node budget b (from found_at) under `prior`.
fn at(t: &Task, r: &Res, prior: &Prior, b: usize) -> (bool, bool) {
    let f: Vec<Program> = r.found.iter().zip(&r.found_at).filter(|x| *x.1 <= b).map(|x| x.0.clone()).collect();
    (!f.is_empty(), !f.is_empty() && solves(&prior_order(&f, prior), t))
}

fn row(label: &str, tasks: &[Task], idx: &[usize], r: &[Res], prior_of: &dyn Fn(usize) -> Prior, budgets: &[usize], ps: &[Option<Program>]) {
    let n = idx.len();
    let cells: Vec<String> = budgets
        .iter()
        .map(|&b| {
            let v: Vec<(bool, bool)> = idx.iter().zip(r).map(|(&i, x)| at(&tasks[i], x, &prior_of(i), b)).collect();
            let (c, a) = (v.iter().filter(|x| x.0).count(), v.iter().filter(|x| x.1).count());
            format!("{c} / {a} ({:.1}%)", pct(a, n))
        })
        .collect();
    let solved = idx.iter().filter(|&&i| ps[i].is_some()).count();
    let capped = r.iter().filter(|x| x.secs >= CAP_S as f64).count();
    let mean_nodes = r.iter().map(|x| x.nodes).sum::<usize>() as f64 / n.max(1) as f64;
    println!("| {label} | {} | {solved} | {mean_nodes:.0} | {capped} |", cells.join(" | "));
}

fn header(budgets: &[usize]) {
    let b: Vec<String> = budgets.iter().map(|b| format!("cov / acc @{b}")).collect();
    println!("| arm | {} | has correct program | mean nodes | hit {CAP_S} s cap |", b.join(" | "));
    println!("|---|{}---|---|---|", "---|".repeat(budgets.len()));
}

fn others(ps: &[Option<Program>], f: Option<usize>) -> Vec<Program> {
    ps.iter().enumerate().filter(|(i, _)| Some(i % FOLDS) != f).filter_map(|(_, p)| p.clone()).collect()
}

fn sleep_report(label: &str, ps: &[Program]) -> Library {
    let (lib, log, rej) = compress(ps, &Library::default(), MAX_NEW);
    println!("{label}: {} programs, DL {:.1} bits -> {:.1}; accepted {}", ps.len(), Library::default().total_dl(ps), lib.total_dl(ps), lib.entries.len());
    let rw: Vec<Program> = ps.iter().map(|p| lib.rewrite(p)).collect();
    for j in 0..lib.entries.len() {
        let uses = rw.iter().filter(|p| p.ops.iter().any(|o| matches!(o, Op::Lib { id, .. } if *id as usize == j))).count();
        println!("    {}  (used by {uses}, gate {:.1} -> {:.1} bits)", lib.describe(j), log[j].0, log[j].1);
    }
    match rej {
        Some((d, b)) => println!("    best rejected: {d} (+{b:.1} bits)"),
        None => println!("    no candidate recurs in 2+ programs"),
    }
    lib
}

pub fn main(eval: bool) {
    let t0 = Instant::now();
    let nodes = env("ARC_DEEP_NODES", 300000);
    let bn = Budget { time: Duration::from_secs(CAP_S), max_nodes: nodes, ..Budget::default() };
    let bt = Budget { time: Duration::from_millis(env("ARC_DEEP_MS", 5000) as u64), ..Budget::default() };
    let b15 = Budget { time: Duration::from_millis(env("ARC_BUDGET_MS", 1500) as u64), ..Budget::default() };
    let nb = [3000, 30000, nodes];
    let empty = Library::default();
    let train = load("training");
    let all: Vec<usize> = (0..train.len()).collect();
    // v2 wake: uniform prior, depth 3, time budget (as v2 and v3 round 0).
    let uni = [Cfg { prior: Prior::uniform(), ops: all_ops() }];
    let r0 = run(&train, &all, &uni, |_| 0, MAX_DEPTH, b15);
    let v2p = progs(&train, &[&r0]);
    let pri: Vec<Cfg> = (0..FOLDS).map(|f| cfg(&empty, &others(&v2p, Some(f)))).collect();
    // Deep wake on training, cross-fitted learned order.
    let d4 = run(&train, &all, &pri, |i| i % FOLDS, DEPTH, bn);
    let deep = progs(&train, &[&r0, &d4]);
    println!("training wake done, {:.0}s", t0.elapsed().as_secs_f64());
    if !eval {
        let d3 = run(&train, &all, &pri, |i| i % FOLDS, MAX_DEPTH, bn);
        let pf = |i: usize| pri[i % FOLDS].prior.clone();
        println!("\n-- cross-fitted training (400), learned-prior order, node budget {nodes} --");
        header(&nb);
        row("v2 wake: uniform, depth 3, 1.5 s", &train, &all, &r0, &|_| Prior::uniform(), &nb, &v2p);
        row("learned, depth 3", &train, &all, &d3, &pf, &nb, &progs(&train, &[&d3]));
        row("learned, depth 4 (deep wake)", &train, &all, &d4, &pf, &nb, &progs(&train, &[&d4]));
        for (name, r) in [("depth 3", &d3), ("depth 4", &d4)] {
            let ok = |i: usize, p: &Program| train[i].test.iter().all(|(x, y)| p.run(x).as_ref() == Some(y));
            let longest = |k: usize| all.iter().filter(|&&i| r[i].found.iter().any(|p| chain(p).len() >= k && ok(i, p))).count();
            let full = r.iter().filter(|x| x.found.len() >= Budget::default().max_found).count();
            let spent = r.iter().filter(|x| x.nodes >= nodes).count();
            println!("{name}: tasks with any correct program of chain length >=3: {}, ==4: {}; stopped by max_found: {full}; by node budget: {spent}; other (exhausted/cap): {}", longest(3), longest(4), 400 - full - spent);
        }
        println!("v2 wake programs: {}", shape(&v2p));
        println!("depth-3 learned programs: {}", shape(&progs(&train, &[&d3])));
        println!("depth-4 learned programs: {}", shape(&progs(&train, &[&d4])));
        println!("pooled deep wake (v2 + depth 4, fewest bits): {}", shape(&deep));
        println!("\n-- MDL-gated sleep on pooled deep wake programs --");
        for f in 0..FOLDS {
            sleep_report(&format!("fold {f} library (other folds)"), &others(&deep, Some(f)));
        }
        sleep_report("all 400 training", &others(&deep, None));
        sleep_report("(reference) v2 wake, all 400", &others(&v2p, None));
    } else {
        let lib = sleep_report("library: all 400 training, pooled deep wake", &others(&deep, None));
        let ev = load("evaluation");
        let idx: Vec<usize> = (0..ev.len()).collect();
        let mut arms = vec![("v2, depth 3", cfg(&empty, &others(&v2p, None)), MAX_DEPTH), ("deep, depth 4", cfg(&empty, &others(&deep, None)), DEPTH)];
        if !lib.entries.is_empty() {
            arms.push(("deep + library, depth 4", cfg(&lib, &others(&deep, None)), DEPTH));
        }
        println!("\n-- evaluation (400), run once; priors and library from all 400 training tasks --");
        header(&nb);
        for (label, c, depth) in arms {
            let c = [c];
            let rn = run(&ev, &idx, &c, |_| 0, depth, bn);
            let rt = run(&ev, &idx, &c, |_| 0, depth, bt);
            let p = &c[0].prior;
            let (ct, at_) = (rt.iter().filter(|r| !r.found.is_empty()).count(), idx.iter().filter(|&&i| !rt[i].found.is_empty() && solves(&prior_order(&rt[i].found, p), &ev[i])).count());
            row(label, &ev, &idx, &rn, &|_| p.clone(), &nb, &progs(&ev, &[&rn]));
            println!("  {label} at {} ms: cov / acc {ct} / {at_} ({:.1}%)", env("ARC_DEEP_MS", 5000), pct(at_, idx.len()));
            println!("  {label} programs: {}", shape(&progs(&ev, &[&rn, &rt])));
        }
    }
    println!("total time: {:.1}s", t0.elapsed().as_secs_f64());
}
