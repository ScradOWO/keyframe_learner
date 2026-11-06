//! `cargo run --release -- [train|eval]`: dataset stats plus the DSL baseline.
//! Scoring: 2 attempts per test input; a task counts only if every test input is solved.

use arc::dsl::{attempts, mdl_order, search, Program, FAMILIES, MAX_DEPTH};
use arc::{load_dir, print_stats};
use std::path::PathBuf;
use std::time::Instant;

const ATTEMPTS: usize = 2;

fn main() {
    let split = std::env::args().nth(1).unwrap_or_else(|| "train".into());
    let sub = match split.as_str() {
        "train" => "training",
        "eval" => "evaluation",
        _ => {
            eprintln!("usage: arc [train|eval]");
            std::process::exit(2);
        }
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../datasets/arc/ARC-AGI-master/data").join(sub);
    let tasks = load_dir(&dir).unwrap_or_else(|e| {
        eprintln!("load failed: {e}");
        std::process::exit(1);
    });
    println!("== {sub} ==");
    print_stats(&tasks);

    let t0 = Instant::now();
    let (mut covered, mut mdl_ok, mut first_ok, mut mdl_top1, mut first_top1, mut differ) = (0, 0, 0, 0, 0, 0);
    let (mut tests, mut mdl_tests, mut first_tests, mut nprogs) = (0, 0, 0, 0usize);
    let mut usage = [0usize; FAMILIES.len()];
    let mut solved_names = Vec::new();
    for t in &tasks {
        let found = search(&t.train, MAX_DEPTH);
        nprogs += found.len();
        if !found.is_empty() {
            covered += 1;
        }
        let first: Vec<&Program> = found.iter().collect();
        let mdl = mdl_order(&found);
        let score = |order: &[&Program], k: usize| -> (usize, Option<usize>) {
            // (test inputs solved, index of the program that solved the first test input)
            let mut n = 0;
            let mut idx = None;
            for (ti, (x, y)) in t.test.iter().enumerate() {
                if let Some(&(_, i)) = attempts(order, x, k).iter().find(|(g, _)| g == y) {
                    n += 1;
                    if ti == 0 {
                        idx = Some(i);
                    }
                }
            }
            (n, idx)
        };
        tests += t.test.len();
        let (m, midx) = score(&mdl, ATTEMPTS);
        let (f, _) = score(&first, ATTEMPTS);
        mdl_tests += m;
        first_tests += f;
        if score(&mdl, 1).0 == t.test.len() {
            mdl_top1 += 1;
        }
        if score(&first, 1).0 == t.test.len() {
            first_top1 += 1;
        }
        // Tasks where the two rankings make a different first guess on some test input.
        if t.test.iter().any(|(x, _)| attempts(&mdl, x, 1).first().map(|a| &a.0) != attempts(&first, x, 1).first().map(|a| &a.0)) {
            differ += 1;
        }
        if f == t.test.len() {
            first_ok += 1;
        }
        if m == t.test.len() {
            mdl_ok += 1;
            let p = mdl[midx.unwrap()];
            for fam in p.families() {
                usage[fam] += 1;
            }
            solved_names.push(format!("{} [{}, {:.1} bits]", t.id, p.describe(), p.bits()));
        }
    }
    let n = tasks.len();
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!("\n-- DSL baseline: depth <= {MAX_DEPTH}, {ATTEMPTS} attempts per test input, background = 0 --");
    println!("consistent programs found: {nprogs} total");
    println!("coverage (any program fits all train pairs): {covered} / {n} ({:.1}%)", pct(covered, n));
    println!("MDL choice, task accuracy:   {mdl_ok} / {n} ({:.1}%)  precision {mdl_ok}/{covered} ({:.1}%)", pct(mdl_ok, n), pct(mdl_ok, covered));
    println!("MDL choice, 1 attempt only:  {mdl_top1} / {n} ({:.1}%)", pct(mdl_top1, n));
    println!("first-found (DFS order):     {first_ok} / {n} ({:.1}%)  precision {first_ok}/{covered} ({:.1}%)", pct(first_ok, n), pct(first_ok, covered));
    println!("first-found, 1 attempt only: {first_top1} / {n} ({:.1}%)", pct(first_top1, n));
    println!("tasks where MDL and first-found top guesses differ: {differ}");
    println!("test inputs solved: MDL {mdl_tests} / {tests}, first-found {first_tests} / {tests}");
    println!("primitive usage among MDL-solved tasks:");
    for (name, u) in FAMILIES.iter().zip(usage) {
        if u > 0 {
            println!("  {name:<10} {u}");
        }
    }
    println!("solved tasks:");
    for s in &solved_names {
        println!("  {s}");
    }
    println!("search time: {:.2}s", t0.elapsed().as_secs_f64());
}
