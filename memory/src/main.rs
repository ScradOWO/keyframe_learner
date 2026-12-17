//! `kfmem`: command-line front end of the keyframe memory, driven by baselines/keyframe.py.
//!
//! Authors: Atharva Keskar, Romit Basak, Darshan Kedari. Date: 2026-11-29. CS 7170 Advanced Perception.
//!
//!     kfmem step  --task T.tsk --out S.kfm [--state PREV.kfm] [--deltas-out D.kfd]
//!                 [--k 64 --r 16 --growth dl --q 16 --z 3 --shrink 300 --pool 40 --seed 1 --s2-off V --d-off N]
//!     kfmem score --state S.kfm --queries Q.qry --out O.f32 [--deltas D.kfd] [--threads N]
//!     kfmem info  --state S.kfm
//!
//! `step` learns one task (then sleeps) and prints a JSON summary. The memory settings apply only when there is no
//! previous state; a later task reuses the settings saved in the state. `score` writes rows x 80 little-endian f32 scores
//! (minus bits; -inf for classes with no keyframe).

use kfmem::{parse_queries, parse_task, Cfg, Growth, Made, Mem};
use std::collections::HashMap;
use std::process::exit;
use std::time::Instant;

/// Value of `--name` from the parsed arguments, or a default.
fn get<T: std::str::FromStr>(a: &HashMap<String, String>, name: &str, default: T) -> T {
    a.get(name)
        .map(|v| {
            v.parse()
                .unwrap_or_else(|_| die(&format!("bad value for --{name}: {v}")))
        })
        .unwrap_or(default)
}

/// Require a named CLI argument and display a useful error if missing.
fn need<'a>(a: &'a HashMap<String, String>, name: &str) -> &'a str {
    a.get(name)
        .map(|s| s.as_str())
        .unwrap_or_else(|| die(&format!("missing --{name}")))
}

/// Print the failure reason and return a nonzero process status.
fn die(msg: &str) -> ! {
    eprintln!("kfmem: {msg}");
    exit(2)
}

/// Load the requested file or report the failing path.
fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| die(&format!("{path}: {e}")))
}

/// Write via a temporary file and rename, so a killed run never leaves a half-written state.
fn write(path: &str, bytes: &[u8]) {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes).unwrap_or_else(|e| die(&format!("{tmp}: {e}")));
    std::fs::rename(&tmp, path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
}

/// Resolve the thread count from CLI flags, environment and hardware.
fn threads(a: &HashMap<String, String>) -> usize {
    let auto = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    get(
        a,
        "threads",
        std::env::var("KFMEM_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(auto),
    )
    .max(1)
}

/// One task: load or create the memory, learn the task file, sleep, save state and deltas, print a summary.
fn step(a: &HashMap<String, String>) {
    let t0 = Instant::now();
    let (k, task) = parse_task(&read(need(a, "task"))).unwrap_or_else(|e| die(&e.to_string()));
    // A resumed run uses the checkpoint's settings. Only a new memory reads the model flags.
    let mut m = match a.get("state") {
        Some(p) => Mem::from_state_bytes(&read(p)).unwrap_or_else(|e| die(&e.to_string())),
        None => {
            let d = Cfg::default();
            let growth = Growth::parse(&get(a, "growth", "dl".to_string()))
                .unwrap_or_else(|| die("--growth must be dl, one or gate"));
            let cfg = Cfg {
                k: get(a, "k", d.k),
                r: get(a, "r", d.r),
                z: get(a, "z", d.z),
                q: get(a, "q", d.q),
                shrink: get(a, "shrink", d.shrink),
                growth,
                pool: get(a, "pool", d.pool),
            };
            Mem::new(
                cfg,
                get(a, "s2-off", 1.0f32),
                get(a, "d-off", 0usize),
                get(a, "seed", 1u64),
            )
        }
    };
    // Check the feature dimension before learning and consolidating this task.
    if k != m.cfg.k {
        die(&format!(
            "task rows have {k} numbers, memory expects K = {}",
            m.cfg.k
        ));
    }
    let before = m.kfs.len();
    m.learn_task(&task).unwrap_or_else(|e| die(&e.to_string()));
    let learn_sec = t0.elapsed().as_secs_f64();
    // Inference needs the saved state alone. Write reconstruction coefficients separately.
    write(
        need(a, "out"),
        &m.state_bytes().unwrap_or_else(|e| die(&e.to_string())),
    );
    if let Some(p) = a.get("deltas-out") {
        write(p, &m.deltas_bytes());
    }
    // Report the largest change in bits among accepted pool and split candidates.
    let (n_kf, dirs, deltas) = m.sizes();
    let s = &m.stats;
    let worst = m
        .log
        .iter()
        .filter(|c| matches!(c.made, Made::Pool | Made::Split))
        .map(|c| c.delta_bits)
        .fold(f64::NEG_INFINITY, f64::max);
    println!(
        "{{\"rows\": {}, \"keyframes_before\": {before}, \"keyframes\": {n_kf}, \"directions\": {dirs}, \"delta_floats\": {deltas}, \
\"k\": {}, \"growth\": \"{}\", \"first\": {}, \"pool_tests\": {}, \"pool_accepted\": {}, \"splits\": {}, \"merged\": {}, \
\"pframes\": {}, \"pooled\": {}, \"max_created_delta_bits\": {}, \"learn_sec\": {learn_sec:.3}}}",
        task.rows.len(), m.cfg.k, m.cfg.growth.name(), s.first, s.pool_tests, s.pool_accepted, s.splits, s.merged, s.pframes, s.pooled,
        if worst.is_finite() { format!("{worst:.3}") } else { "null".to_string() }
    );
}

/// Score a query file with a saved memory.
fn score(a: &HashMap<String, String>) {
    let mut m =
        Mem::from_state_bytes(&read(need(a, "state"))).unwrap_or_else(|e| die(&e.to_string()));
    if let Some(p) = a.get("deltas") {
        m.load_deltas(&read(p))
            .unwrap_or_else(|e| die(&e.to_string()));
    }
    let (k, rows) =
        parse_queries(&read(need(a, "queries"))).unwrap_or_else(|e| die(&e.to_string()));
    if k != m.cfg.k {
        die(&format!(
            "query rows have {k} numbers, memory expects K = {}",
            m.cfg.k
        ));
    }
    let (s, z) = m.score_z(&rows, threads(a));
    let f32_bytes =
        |v: Vec<f32>| -> Vec<u8> { v.into_iter().flat_map(|x| x.to_le_bytes()).collect() };
    write(need(a, "out"), &f32_bytes(s));
    // optional: per-class gate z-scores for the gate threshold rule, same layout as the scores
    if let Some(p) = a.get("z-out") {
        write(p, &f32_bytes(z));
    }
}

/// Write pseudo-examples drawn from a saved memory's keyframes as a TSK1 file (labels plus K numbers per row).
fn sample(a: &HashMap<String, String>) {
    let m = Mem::from_state_bytes(&read(need(a, "state"))).unwrap_or_else(|e| die(&e.to_string()));
    let rows = m.sample(get(a, "per-class", 200usize), get(a, "seed", 1u64));
    let mut allowed: Vec<u32> = rows.iter().map(|(l, _)| *l as u32).collect();
    allowed.sort();
    allowed.dedup();
    let mut b = b"TSK1".to_vec();
    b.extend((rows.len() as u64).to_le_bytes());
    b.extend((m.cfg.k as u32).to_le_bytes());
    b.extend((allowed.len() as u32).to_le_bytes());
    allowed.iter().for_each(|v| b.extend(v.to_le_bytes()));
    for (l, x) in &rows {
        b.extend((*l as u32).to_le_bytes());
        x.iter().for_each(|v| b.extend(v.to_le_bytes()));
    }
    write(need(a, "out"), &b);
}

/// Print a saved memory's size as JSON.
fn info(a: &HashMap<String, String>) {
    let m = Mem::from_state_bytes(&read(need(a, "state"))).unwrap_or_else(|e| die(&e.to_string()));
    let (n_kf, dirs, deltas) = m.sizes();
    println!("{{\"keyframes\": {n_kf}, \"directions\": {dirs}, \"delta_floats\": {deltas}, \"k\": {}, \"r\": {}, \"growth\": \"{}\"}}", m.cfg.k, m.cfg.r, m.cfg.growth.name());
}

/// Dispatch a single learning, scoring or inspection command.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        die("usage: kfmem step|score|info|sample --name value ...")
    };
    let mut a = HashMap::new();
    let mut it = args[1..].iter();
    while let Some(k) = it.next() {
        let name = k
            .strip_prefix("--")
            .unwrap_or_else(|| die(&format!("unexpected argument {k}")));
        let v = it
            .next()
            .unwrap_or_else(|| die(&format!("--{name} needs a value")));
        a.insert(name.to_string(), v.clone());
    }
    match cmd.as_str() {
        "step" => step(&a),
        "score" => score(&a),
        "info" => info(&a),
        "sample" => sample(&a),
        _ => die("usage: kfmem step|score|info|sample --name value ..."),
    }
}
