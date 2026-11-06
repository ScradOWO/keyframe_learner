//! `arc sleep [eval]`: wake / sleep rounds with library learning (see `arc::library`).
//!
//! Round 0 is v2: learned prior, no library. Round r >= 1 is v3: the library after
//! r sleeps plus the prior refit on rewritten programs. Wake programs are the
//! fewest-bits correct program per fitting task, pooled over every run so far.

use super::{env, load, pct, solves, Res, ALPHA, FOLDS};
use arc::dsl::{all_ops, prior_order, search_ops, search_prior, Budget, Op, Prior, Program, MAX_DEPTH};
use arc::library::{flatten_prog, sleep as compress, Library};
use arc::Task;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const ROUNDS: usize = 3;
pub(crate) const MAX_NEW: usize = 8;
const NB: [usize; 3] = [300, 1000, 3000];
/// Safety cap for node-budget runs; a task that hits it is counted and reported.
const NODE_RUN_CAP_S: u64 = 30;

pub(crate) struct Cfg {
    pub(crate) prior: Prior,
    pub(crate) ops: Vec<Op>,
}

pub(crate) fn cfg(lib: &Library, progs: &[Program]) -> Cfg {
    let rw: Vec<Program> = progs.iter().map(|p| lib.rewrite(p)).collect();
    let prior = Prior::fit_lib(&rw.iter().collect::<Vec<_>>(), ALPHA, &lib.vars());
    let ops = all_ops().into_iter().chain(lib.all_instances()).collect();
    Cfg { prior, ops }
}

/// Per test task, per round.
#[derive(Clone, Default)]
struct Rec {
    hit: Option<usize>,
    acc_b: [bool; 3],
    cov_t: bool,
    acc_t: bool,
    capped: bool,
}

/// (node-budget result, time-budget result) for each task in `idx`.
fn run2(tasks: &[Task], idx: &[usize], c: &Cfg) -> Vec<(Res, Res)> {
    let bt = Budget { time: Duration::from_millis(env("ARC_BUDGET_MS", 1500) as u64), ..Budget::default() };
    let bn = Budget { time: Duration::from_secs(NODE_RUN_CAP_S), max_nodes: NB[2], ..Budget::default() };
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<Option<(Res, Res)>>> = idx.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..env("ARC_THREADS", 6) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= idx.len() {
                    break;
                }
                let t = &tasks[idx[k]];
                let tests: Vec<_> = t.test.iter().map(|p| p.0.clone()).collect();
                let go = |b: &Budget| {
                    let r = search_ops(&t.train, &tests, &c.prior, &c.ops, MAX_DEPTH, b);
                    Res { found: r.found, found_at: r.found_at, secs: r.secs, nodes: r.nodes, first_hit: r.first_hit }
                };
                *out[k].lock().unwrap() = Some((go(&bn), go(&bt)));
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn rec(t: &Task, (n, tm): &(Res, Res), prior: &Prior) -> Rec {
    let mut acc_b = [false; 3];
    for (k, &b) in NB.iter().enumerate() {
        let f: Vec<Program> = n.found.iter().zip(&n.found_at).filter(|x| *x.1 <= b).map(|x| x.0.clone()).collect();
        acc_b[k] = !f.is_empty() && solves(&prior_order(&f, prior), t);
    }
    Rec {
        hit: n.first_hit.map(|h| h.0),
        acc_b,
        cov_t: !tm.found.is_empty(),
        acc_t: !tm.found.is_empty() && solves(&prior_order(&tm.found, prior), t),
        capped: n.nodes < NB[2] && n.secs >= NODE_RUN_CAP_S as f64,
    }
}

/// Pool correct programs (flattened, fewest bits) into `best`.
pub(crate) fn wake(t: &Task, rs: &[&Res], best: &mut Option<Program>) {
    for r in rs {
        for p in &r.found {
            if t.test.iter().all(|(x, y)| p.run(x).as_ref() == Some(y)) {
                let f = flatten_prog(p);
                if best.as_ref().is_none_or(|b| f.bits() < b.bits()) {
                    *best = Some(f);
                }
            }
        }
    }
}

/// Wake/sleep protocol: libraries from `fit_idx` of `fit`, scored on `test_idx` of `test`.
/// `best` holds the round-0 (uniform search) wake programs for every fit task.
fn protocol(label: &str, fit: &[Task], fit_idx: &[usize], test: &[Task], test_idx: &[usize], mut best: Vec<Option<Program>>) -> Vec<Vec<Rec>> {
    let mut lib = Library::default();
    let mut recs = vec![Vec::new(); test_idx.len()];
    for r in 0..=ROUNDS {
        let progs: Vec<Program> = fit_idx.iter().filter_map(|&i| best[i].clone()).collect();
        if r > 0 {
            let before = lib.total_dl(&progs);
            let (l, log, rej) = compress(&progs, &lib, MAX_NEW);
            let old = lib.entries.len();
            lib = l;
            println!(
                "{label} sleep {r}: {} solved programs; DL {:.1} bits (no library {:.1}) -> {:.1} after sleep; library {} (+{})",
                progs.len(), before, Library::default().total_dl(&progs), lib.total_dl(&progs), lib.entries.len(), log.len()
            );
            let rw: Vec<Program> = progs.iter().map(|p| lib.rewrite(p)).collect();
            for j in old..lib.entries.len() {
                let uses = rw.iter().filter(|p| p.ops.iter().any(|o| matches!(o, Op::Lib { id, .. } if *id as usize == j))).count();
                println!("    {}  (used by {uses} programs, gate {:.1} -> {:.1} bits)", lib.describe(j), log[j - old].0, log[j - old].1);
            }
            match rej {
                Some((d, b)) => println!("    best rejected: {d} (+{b:.1} bits)"),
                None => println!("    no candidate recurs in 2+ programs"),
            }
        }
        let c = cfg(&lib, &progs);
        let res = run2(test, test_idx, &c);
        for (k, &i) in test_idx.iter().enumerate() {
            recs[k].push(rec(&test[i], &res[k], &c.prior));
        }
        if r < ROUNDS {
            // Train-mode fit and test sets are disjoint folds of one split.
            let fr = run2(fit, fit_idx, &c);
            for (k, &i) in fit_idx.iter().enumerate() {
                wake(&fit[i], &[&fr[k].0, &fr[k].1], &mut best[i]);
            }
        }
    }
    recs
}

fn table(title: &str, recs: &[Vec<Rec>]) {
    let n = recs.len();
    println!("\n{title} ({n} tasks)");
    println!("| round | cov / acc (prec) @300 | @1000 | @3000 | time {} ms: cov / acc (prec) | nodes to first hit, geo-mean v2 / this (paired n) |", env("ARC_BUDGET_MS", 1500));
    println!("|---|---|---|---|---|---|");
    for r in 0..=ROUNDS {
        let cell = |c: usize, a: usize| format!("{c} / {a} ({:.1}%)", pct(a, c));
        let b: Vec<String> = (0..3).map(|k| cell(recs.iter().filter(|x| x[r].hit.is_some_and(|h| h <= NB[k])).count(), recs.iter().filter(|x| x[r].acc_b[k]).count())).collect();
        let t = cell(recs.iter().filter(|x| x[r].cov_t).count(), recs.iter().filter(|x| x[r].acc_t).count());
        let both: Vec<(usize, usize)> = recs.iter().filter_map(|x| Some((x[0].hit?, x[r].hit?))).collect();
        let geo = |f: &dyn Fn(&(usize, usize)) -> usize| (both.iter().map(|p| (f(p) as f64 + 1.0).ln()).sum::<f64>() / both.len().max(1) as f64).exp();
        let name = if r == 0 { "v2".to_string() } else { format!("v3 sleep {r}") };
        println!("| {name} | {} | {} | {} | {t} | {:.1} / {:.1} ({}) |", b[0], b[1], b[2], geo(&|p| p.0), geo(&|p| p.1), both.len());
    }
    let capped = recs.iter().flatten().filter(|x| x.capped).count();
    println!("  accuracy in percent of {n}: @1000 {}", (0..=ROUNDS).map(|r| format!("r{r} {:.1}%", pct(recs.iter().filter(|x| x[r].acc_b[1]).count(), n))).collect::<Vec<_>>().join(", "));
    println!("  node-budget runs that hit the {NODE_RUN_CAP_S} s safety cap: {capped}");
}

pub fn main(eval: bool) {
    let t0 = Instant::now();
    let train = load("training");
    let all: Vec<usize> = (0..train.len()).collect();
    // Round-0 wake programs: uniform prior, time budget (as v2).
    let bt = Budget { time: Duration::from_millis(env("ARC_BUDGET_MS", 1500) as u64), ..Budget::default() };
    let best0: Vec<Option<Program>> = {
        let next = AtomicUsize::new(0);
        let out: Vec<Mutex<Option<Program>>> = train.iter().map(|_| Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..env("ARC_THREADS", 6) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= train.len() {
                        break;
                    }
                    let t = &train[i];
                    let tests: Vec<_> = t.test.iter().map(|p| p.0.clone()).collect();
                    let r = search_prior(&t.train, &tests, &Prior::uniform(), MAX_DEPTH, &bt);
                    let res = Res { found: r.found, found_at: r.found_at, secs: r.secs, nodes: r.nodes, first_hit: r.first_hit };
                    let mut b = None;
                    wake(t, &[&res], &mut b);
                    *out[i].lock().unwrap() = b;
                });
            }
        });
        out.into_iter().map(|m| m.into_inner().unwrap()).collect()
    };
    println!("uniform wake on training: {} solved, {:.1}s", best0.iter().flatten().count(), t0.elapsed().as_secs_f64());
    if !eval {
        let mut recs = Vec::new();
        for f in 0..FOLDS {
            let fit: Vec<usize> = all.iter().copied().filter(|i| i % FOLDS != f).collect();
            let test: Vec<usize> = all.iter().copied().filter(|i| i % FOLDS == f).collect();
            recs.extend(protocol(&format!("fold {f}"), &train, &fit, &train, &test, best0.clone()));
            println!("  fold {f} done, {:.0}s", t0.elapsed().as_secs_f64());
        }
        table("cross-fitted training: library and prior built on 3 folds, scored on the 4th", &recs);
    } else {
        let ev = load("evaluation");
        let idx: Vec<usize> = (0..ev.len()).collect();
        let recs = protocol("all training", &train, &all, &ev, &idx, best0);
        table("evaluation: library and prior built on all 400 training tasks", &recs);
    }
    println!("total time: {:.1}s", t0.elapsed().as_secs_f64());
}
