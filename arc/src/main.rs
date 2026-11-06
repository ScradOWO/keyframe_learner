//! `cargo run --release -- [train|eval]`: DSL search with a uniform and a learned prior.
//! Scoring: 2 attempts per test input; a task counts only if every test input is solved.
//!
//! train: all 400 training tasks; folds by index % 4, fold 3 is training-dev.
//!        The learned prior for a task is fit on the other three folds (cross-fit),
//!        so the dev row's prior is fit on folds 0-2 only.
//! eval:  fits the prior on all 400 training tasks, then scores evaluation.
//!
//! sleep [eval]: wake (solve) / sleep (compress solved programs into library
//!        primitives) rounds; v2 vs v3 at node budgets and the time budget.
//!        Without `eval`: cross-fitted over training folds. With `eval`: library
//!        built on all 400 training tasks, then evaluation scored once.
//!
//! deep [eval]: depth-4 wake, then v3 sleep on its programs (see `deep.rs`).
//!
//! Env: ARC_BUDGET_MS (default 1500), ARC_NODES (node budget, replaces the time budget), ARC_THREADS (default 6), ARC_NO_ORDER=1
//! skips the learned-order search, ARC_LIST=1 lists unsolved non-dev training ids,
//! ARC_BG_MOST=1 switches background to "always most common" for comparison.

use arc::dsl::{Op, attempts, mdl_order, prior_order, search_prior, Budget, Prior, Program, FAMILIES, MAX_DEPTH};
use arc::{load_dir, print_stats, Task};
use std::path::PathBuf;

mod deep;
mod sleep;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const ATTEMPTS: usize = 2;
const FOLDS: usize = 4;
const DEV: usize = 3;
const ALPHA: f64 = 2.0;
static DIAG: Mutex<Vec<String>> = Mutex::new(Vec::new());
const NODE_BUDGETS: [usize; 6] = [30, 100, 300, 1000, 3000, 10000];

fn env(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn budget_label() -> String {
    match env("ARC_NODES", 0) {
        0 => format!("{} ms/task", env("ARC_BUDGET_MS", 1500)),
        n => format!("{n} nodes/task"),
    }
}

fn load(sub: &str) -> Vec<Task> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../datasets/arc/ARC-AGI-master/data").join(sub);
    load_dir(&dir).unwrap_or_else(|e| {
        eprintln!("load failed: {e}");
        std::process::exit(1);
    })
}

struct Res {
    found: Vec<Program>,
    found_at: Vec<usize>,
    secs: f64,
    nodes: usize,
    first_hit: Option<(usize, f64)>,
}

/// Search every task in parallel, task i under `priors[which(i)]`.
fn run(tasks: &[Task], priors: &[Prior], which: impl Fn(usize) -> usize + Sync) -> Vec<Res> {
    // ARC_NODES > 0: deterministic node budget (60 s safety cap per task), else the time budget.
    let budget = match env("ARC_NODES", 0) {
        0 => Budget { time: Duration::from_millis(env("ARC_BUDGET_MS", 1500) as u64), ..Budget::default() },
        n => Budget { time: Duration::from_secs(60), max_nodes: n, ..Budget::default() },
    };
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<Option<Res>>> = tasks.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..env("ARC_THREADS", 6) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= tasks.len() {
                    break;
                }
                let t = &tasks[i];
                let tests: Vec<_> = t.test.iter().map(|p| p.0.clone()).collect();
                let r = search_prior(&t.train, &tests, &priors[which(i)], MAX_DEPTH, &budget);
                *out[i].lock().unwrap() = Some(Res { found: r.found, found_at: r.found_at, secs: r.secs, nodes: r.nodes, first_hit: r.first_hit });
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn solves(order: &[&Program], t: &Task) -> bool {
    t.test.iter().all(|(x, y)| attempts(order, x, ATTEMPTS).iter().any(|(g, _)| g == y))
}

/// The fewest-bits consistent program that is right on every test input alone.
fn correct_prog(found: &[Program], t: &Task) -> Option<Program> {
    mdl_order(found).into_iter().find(|p| t.test.iter().all(|(x, y)| p.run(x).as_ref() == Some(y))).cloned()
}

fn pct(a: usize, b: usize) -> f64 {
    100.0 * a as f64 / b.max(1) as f64
}

/// One table row: coverage, then accuracy / precision for MDL, learned, first-found.
fn row(label: &str, idx: &[usize], tasks: &[Task], res: &[Res], prior_of: &dyn Fn(usize) -> Prior) {
    let (mut cov, mut m, mut l, mut f, mut nonlocal, mut differ) = (0, 0, 0, 0, 0, 0);
    for &i in idx {
        let (t, r) = (&tasks[i], &res[i]);
        if r.found.is_empty() {
            continue;
        }
        cov += 1;
        nonlocal += r.found.iter().any(|p| !matches!(p.ops.last(), Some(Op::Local(_)))) as usize;
        let (mo, lo) = (mdl_order(&r.found), prior_order(&r.found, &prior_of(i)));
        differ += t.test.iter().any(|(x, _)| attempts(&mo, x, 1).first().map(|a| a.0.clone()) != attempts(&lo, x, 1).first().map(|a| a.0.clone())) as usize;
        m += solves(&mo, t) as usize;
        l += solves(&lo, t) as usize;
        f += solves(&r.found.iter().collect::<Vec<_>>(), t) as usize;
    }
    DIAG.lock().unwrap().push(format!("{label}: coverage without local-rule-only tasks {nonlocal}/{} ({:.1}%); MDL vs learned top-1 differ on {differ} tasks", idx.len(), pct(nonlocal, idx.len())));
    let n = idx.len();
    let cell = |a: usize| format!("{a} ({:.1}%) / {:.1}%", pct(a, n), pct(a, cov));
    println!("| {label} | {cov}/{n} ({:.1}%) | {} | {} | {} |", pct(cov, n), cell(m), cell(l), cell(f));
}

fn header() {
    println!("| split | coverage | MDL acc / prec | learned acc / prec | first-found acc / prec |");
    println!("|---|---|---|---|---|");
}

/// Coverage when the search had only B nodes, uniform vs learned order.
fn order_report(idx: &[usize], tasks: &[Task], uni: &[Res], lrn: &[Res], prior_of: &dyn Fn(usize) -> Prior) {
    let hit = |r: &Res, b: usize| r.first_hit.is_some_and(|(n, _)| n <= b);
    print!("  coverage within node budget (uniform / learned order):");
    for b in NODE_BUDGETS {
        let u = idx.iter().filter(|&&i| hit(&uni[i], b)).count();
        let l = idx.iter().filter(|&&i| hit(&lrn[i], b)).count();
        print!("  {b}: {u}/{l}");
    }
    println!();
    let cov = |rs: &[Res]| idx.iter().filter(|&&i| !rs[i].found.is_empty()).count();
    let acc = idx.iter().filter(|&&i| !lrn[i].found.is_empty() && solves(&prior_order(&lrn[i].found, &prior_of(i)), &tasks[i])).count();
    println!("  full time budget: coverage uniform {} / learned {}; learned search + learned ranking accuracy {acc}", cov(uni), cov(lrn));
    let both: Vec<usize> = idx.iter().copied().filter(|&i| uni[i].first_hit.is_some() && lrn[i].first_hit.is_some()).collect();
    let mean = |rs: &[Res], k: usize| both.iter().map(|&i| if k == 0 { rs[i].first_hit.unwrap().0 as f64 } else { rs[i].first_hit.unwrap().1 }).sum::<f64>() / both.len().max(1) as f64;
    let geo = |rs: &[Res]| (both.iter().map(|&i| (rs[i].first_hit.unwrap().0 as f64 + 1.0).ln()).sum::<f64>() / both.len().max(1) as f64).exp();
    println!(
        "  nodes to first hit on {} tasks covered by both: mean {:.0} / {:.0}, geo-mean {:.1} / {:.1}; seconds mean {:.3} / {:.3}",
        both.len(), mean(uni, 0), mean(lrn, 0), geo(uni), geo(lrn), mean(uni, 1), mean(lrn, 1)
    );
    let nodes = |rs: &[Res]| idx.iter().map(|&i| rs[i].nodes).sum::<usize>() as f64 / idx.len() as f64;
    println!("  mean nodes searched per task: {:.0} / {:.0}", nodes(uni), nodes(lrn));
}

fn flush_diag() {
    for d in DIAG.lock().unwrap().drain(..) {
        println!("  {d}");
    }
}

fn usage(idx: &[usize], progs: &[Option<Program>]) {
    let mut u = [0usize; FAMILIES.len()];
    let mut n = 0;
    for &i in idx {
        if let Some(p) = &progs[i] {
            n += 1;
            p.families().into_iter().for_each(|f| u[f] += 1);
        }
    }
    let mut v: Vec<(usize, &str)> = u.iter().copied().zip(FAMILIES).filter(|x| x.0 > 0).collect();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    println!("primitive usage among {n} solved tasks (fewest-bits correct program): {}", v.iter().map(|(c, f)| format!("{f} {c}")).collect::<Vec<_>>().join(", "));
}

fn main() {
    let split = std::env::args().nth(1).unwrap_or_else(|| "train".into());
    if split == "sleep" {
        return sleep::main(std::env::args().nth(2).as_deref() == Some("eval"));
    }
    if split == "deep" {
        return deep::main(std::env::args().nth(2).as_deref() == Some("eval"));
    }
    if split != "train" && split != "eval" {
        eprintln!("usage: arc [train|eval|sleep [eval]|deep [eval]]");
        std::process::exit(2);
    }
    if std::env::var("ARC_BG_MOST").is_ok() {
        arc::dsl::BG_MOST_COMMON.store(true, Ordering::Relaxed);
    }
    let t0 = Instant::now();
    let train = load("training");
    let all: Vec<usize> = (0..train.len()).collect();
    let uni = vec![Prior::uniform()];
    let r_train = run(&train, &uni, |_| 0);
    let progs: Vec<Option<Program>> = train.iter().zip(&r_train).map(|(t, r)| correct_prog(&r.found, t)).collect();
    let fit = |skip: Option<usize>| {
        let ps: Vec<&Program> = all.iter().filter(|&&i| Some(i % FOLDS) != skip).filter_map(|&i| progs[i].as_ref()).collect();
        Prior::fit(&ps, ALPHA)
    };
    println!("training search: {:.1}s", t0.elapsed().as_secs_f64());

    if split == "train" {
        print_stats(&train);
        let priors: Vec<Prior> = (0..FOLDS).map(|f| fit(Some(f))).collect();
        let prior_of = |i: usize| priors[i % FOLDS].clone();
        let dev: Vec<usize> = all.iter().copied().filter(|i| i % FOLDS == DEV).collect();
        let fit_set: Vec<usize> = all.iter().copied().filter(|i| i % FOLDS != DEV).collect();
        println!("\n-- budget {}, depth <= {MAX_DEPTH}, {ATTEMPTS} attempts; learned prior cross-fit over {FOLDS} folds --", budget_label());
        header();
        row("training (400)", &all, &train, &r_train, &prior_of);
        row("training folds 0-2 (300)", &fit_set, &train, &r_train, &prior_of);
        row("training-dev fold 3 (100)", &dev, &train, &r_train, &prior_of);
        flush_diag();
        usage(&all, &progs);
        if std::env::var("ARC_LIST").is_ok() {
            // Non-dev tasks only, so design iteration never looks at the dev fold.
            let un: Vec<&str> = fit_set.iter().filter(|&&i| r_train[i].found.is_empty()).map(|&i| train[i].id.as_str()).collect();
            println!("uncovered non-dev ({}): {}", un.len(), un.join(" "));
            let wrong: Vec<&str> = fit_set.iter().filter(|&&i| !r_train[i].found.is_empty() && progs[i].is_none()).map(|&i| train[i].id.as_str()).collect();
            println!("covered but no correct program, non-dev ({}): {}", wrong.len(), wrong.join(" "));
            for &i in &all {
                if let Some(p) = &progs[i] {
                    println!("  solved {} [{}]", train[i].id, p.describe());
                }
            }
        }
        if std::env::var("ARC_NO_ORDER").is_err() {
            let t1 = Instant::now();
            let r_l = run(&train, &priors, |i| i % FOLDS);
            println!("\n-- search in learned-prior order, same budget ({:.1}s) --", t1.elapsed().as_secs_f64());
            println!("training (400):");
            order_report(&all, &train, &r_train, &r_l, &prior_of);
            println!("training-dev (100):");
            order_report(&dev, &train, &r_train, &r_l, &prior_of);
        }
    } else {
        let eval = load("evaluation");
        print_stats(&eval);
        let prior = vec![fit(None)];
        let idx: Vec<usize> = (0..eval.len()).collect();
        let r_eval = run(&eval, &uni, |_| 0);
        let prior_of = |_| prior[0].clone();
        println!("\n-- evaluation; prior fit on all 400 training tasks; budget {} --", budget_label());
        header();
        row("evaluation (400)", &idx, &eval, &r_eval, &prior_of);
        flush_diag();
        let eprogs: Vec<Option<Program>> = eval.iter().zip(&r_eval).map(|(t, r)| correct_prog(&r.found, t)).collect();
        usage(&idx, &eprogs);
        let r_l = run(&eval, &prior, |_| 0);
        println!("\n-- search in learned-prior order, same budget --");
        order_report(&idx, &eval, &r_eval, &r_l, &prior_of);
    }
    println!("total time: {:.1}s", t0.elapsed().as_secs_f64());
}
