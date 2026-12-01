//! `manifold owod OUTPUT_DIR T1_FEATS [T2_FEATS .. T4_FEATS]`: one continuous memory learns M-OWODB tasks in order.
//! Each FEATS dir is one task's scripts/coco_feats.py output (from scripts/owod.py); only its train_gt / train_bg /
//! train_pos / train_hneg are read (never test_*, never train_part). After each task the memory sleeps (freezes)
//! and is exported to OUTPUT_DIR/memory_incN.bin (KFM1, same as `manifold coco inc`, so Python reads it unchanged).

use super::{BG, Cfg, Mem, read_split};
use crate::data::Sample;
use crate::model::Rng;
use std::time::Instant;

const KINDS: [&str; 4] = ["train_gt", "train_bg", "train_pos", "train_hneg"]; // empty pos / hneg are fine

pub fn main(args: &[String]) {
    let resume = args.first().is_some_and(|a| a == "--resume");
    let n: Option<usize> = args.get(1).and_then(|a| a.parse().ok());
    if (resume && (args.len() < 5 || args.len() > 7 || n.is_none())) || (!resume && (args.len() < 2 || args.len() > 5)) {
        eprintln!("usage: manifold owod OUTPUT_DIR T1_FEATS [T2_FEATS .. T4_FEATS]");
        eprintln!("       manifold owod --resume DONE_TASKS RUN_DIR_OR_KFC OUTPUT_DIR NEXT_FEATS [..]");
        std::process::exit(2);
    }
    let cfg = Cfg { r: 16, z: 3.0, q: 4.0, one: false, fast: true, par: true, short: 0, shrink: 300.0 }; // as `manifold coco`
    let res = if resume {
        let dirs: Vec<&str> = args[4..].iter().map(String::as_str).collect();
        run(&args[3], &dirs, cfg, Some((n.unwrap(), &args[2])), |_, _| {})
    } else {
        let dirs: Vec<&str> = args[1..].iter().map(String::as_str).collect();
        train(&args[0], &dirs, cfg, |_, _| {})
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Training rows of task `t` (0-based): calibration images (id % 10 == 1) dropped. Foreground labels must be this
/// task's new classes 20t..20t+20 (or BG); anything else is an error (checked on calibration rows too).
fn load_task(dir: &str, t: usize) -> Result<Vec<Sample>, String> {
    let mut out = vec![];
    for name in KINDS {
        for s in read_split(dir, name)? {
            if s.label != BG && !(20 * t..20 * (t + 1)).contains(&s.label) {
                return Err(format!("{dir}/{name}: label {} is not a new class of task {} ({}..{})", s.label, t + 1, 20 * t, 20 * (t + 1)));
            }
            let id: u64 = s.group.parse().map_err(|_| format!("{dir}/{name}: image id {:?} is not an integer", s.group))?;
            if id % 5 == 0 {
                return Err(format!("{dir}/{name}: test image {id} in training features"));
            }
            if id % 10 != 1 {
                out.push(s);
            }
        }
    }
    if !out.iter().any(|s| s.label != BG) {
        return Err(format!("{dir}: task {} has no foreground training rows", t + 1));
    }
    if t == 0 && !out.iter().any(|s| s.label == BG) {
        return Err(format!("{dir}: task 1 has no background rows"));
    }
    Ok(out)
}

/// Write `bytes` to a new file `path` (temp file + fsync + hard link): never replaces an existing file, and a crash
/// leaves no half-written `path`.
fn put(path: &str, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let tmp = format!("{path}.{}.tmp", std::process::id());
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).map_err(|e| format!("{tmp}: {e}"))?;
    let r = f.write_all(bytes).and_then(|_| f.sync_all()).and_then(|_| std::fs::hard_link(&tmp, path));
    let _ = std::fs::remove_file(&tmp);
    r.map_err(|e| format!("{path}: {e}"))
}

fn train(out: &str, dirs: &[&str], cfg: Cfg, after: impl FnMut(usize, &Mem)) -> Result<Mem, String> {
    run(out, dirs, cfg, None, after)
}

/// Learn tasks in order into one Mem, loading each from disk only when its turn comes. `resume = Some((done, src))`:
/// start from the compact checkpoint after `done` finished tasks (`src` = run dir holding resume_inc{done}.kfc, or the
/// file itself) and learn tasks done+1.. from `dirs`. Per task: sleep, release deltas, then write resume_incN.kfc
/// (KFC1, compact) and memory_incN.bin (KFM1), never over an existing file; earlier tasks stay if a later one fails.
/// `after(task index, memory)` runs once each is persisted.
fn run(out: &str, dirs: &[&str], cfg: Cfg, resume: Option<(usize, &str)>, mut after: impl FnMut(usize, &Mem)) -> Result<Mem, String> {
    let out = out.trim_end_matches('/');
    let done = resume.map_or(0, |r| r.0);
    if dirs.is_empty() || done > 3 || dirs.len() > 4 - done || (resume.is_some() && done == 0) {
        return Err(format!("need 1..={} task dirs after {done} done tasks (at most 4 tasks, resume count >= 1)", 4 - done.min(3)));
    }
    let path = |n: usize, f: &str| format!("{out}/{f}{n}.{}", if f == "memory_inc" { "bin" } else { "kfc" });
    let mut m = match resume {
        None => {
            if std::path::Path::new(out).exists() {
                return Err(format!("{out} already exists (use a new output directory)"));
            }
            Mem::new(cfg, 1)
        }
        Some((done, src)) => {
            let ck = if std::path::Path::new(src).is_dir() { format!("{}/resume_inc{done}.kfc", src.trim_end_matches('/')) } else { src.to_string() };
            let m = Mem::from_checkpoint(&std::fs::read(&ck).map_err(|e| format!("{ck}: {e}"))?).map_err(|e| format!("{ck}: {e}"))?;
            let key = |c: Cfg| (c.r, c.z.to_bits(), c.q.to_bits(), c.one, c.fast, c.short, c.shrink.to_bits());
            if key(m.cfg) != key(cfg) || m.seed != 1 {
                return Err(format!("{ck}: written with a different config or seed"));
            }
            // a boundary after `done` tasks holds only classes below 20*done, and none of the coming new ones
            if m.per_label.iter().enumerate().any(|(l, &n)| n > 0 && l != BG && l >= 20 * done) || (0..done).any(|t| m.per_label.iter().skip(t * 20).take(20).all(|&n| n == 0)) {
                return Err(format!("{ck}: is not a checkpoint after exactly {done} tasks"));
            }
            for i in 0..dirs.len() {
                for p in [path(done + i + 1, "memory_inc"), path(done + i + 1, "resume_inc")] {
                    if std::path::Path::new(&p).exists() {
                        return Err(format!("{p} already exists (will not overwrite)"));
                    }
                }
            }
            m
        }
    };
    let t0 = Instant::now();
    for (i, dir) in dirs.iter().enumerate() {
        let t = done + i;
        let mut g = load_task(dir, t)?;
        let d = g[0].px.len();
        if g.iter().any(|s| s.px.len() != d) || m.kfs.first().is_some_and(|k| k.mu.len() != d) {
            return Err(format!("{dir}: feature dimension differs from the other rows or tasks (this task's first row is {d})"));
        }
        std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
        // shuffle seeded by task index alone (task 0: as before), so resuming reproduces a one-shot run
        let mut rng = Rng::new(1 ^ 0xC0C0 ^ (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for j in (1..g.len()).rev() {
            g.swap(j, rng.below(j + 1));
        }
        for s in &g {
            m.learn(&s.px, s.label);
        }
        m.sleep();
        m.drop_deltas();
        let ck = m.checkpoint(false).map_err(|e| e.to_string())?;
        put(&path(t + 1, "resume_inc"), &ck)?;
        let bin = path(t + 1, "memory_inc");
        put(&bin, &m.export_bytes())?;
        println!("task {}: {} rows, {} keyframes -> {bin} | {:.0}s", t + 1, g.len(), m.keyframes(), t0.elapsed().as_secs_f32());
        after(t, &m);
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (image id, label, point): a cluster of 30 rows around axis `ax` of an 8-d space.
    fn blob(rng: &mut Rng, ids: &[u64], label: usize, ax: usize) -> Vec<(u64, usize, Vec<f32>)> {
        (0..30).map(|i| (ids[i % ids.len()], label, (0..8).map(|k| (k == ax) as u8 as f32 + (rng.below(1000) as f32 / 1000.0 - 0.5) * 0.1).collect())).collect()
    }

    fn write(dir: &std::path::Path, name: &str, rows: &[(u64, usize, Vec<f32>)]) {
        std::fs::create_dir_all(dir).unwrap();
        let f: Vec<u8> = rows.iter().flat_map(|r| r.2.iter().flat_map(|v| v.to_le_bytes())).collect();
        let t: String = rows.iter().map(|r| format!("{}\t0\t0\t1\t1\t{}\n", r.0, r.1)).collect();
        std::fs::write(dir.join(format!("{name}.f32")), f).unwrap();
        std::fs::write(dir.join(format!("{name}.tsv")), t).unwrap();
    }

    fn task(root: &std::path::Path, n: &str, gt: Vec<(u64, usize, Vec<f32>)>, bg: Vec<(u64, usize, Vec<f32>)>) -> String {
        let d = root.join(n);
        write(&d, "train_gt", &gt);
        write(&d, "train_bg", &bg);
        write(&d, "train_pos", &[]); // zero-byte pair
        write(&d, "train_hneg", &[]);
        d.to_str().unwrap().into()
    }

    #[test]
    fn two_tasks() {
        let root = std::env::temp_dir().join(format!("kf_owod_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut r = Rng::new(5);
        let cfg = Cfg { r: 2, z: 3.0, q: 4.0, one: false, fast: true, par: false, short: 0, shrink: 300.0 };
        let ids = [2, 3, 4];
        let mut gt1 = blob(&mut r, &ids, 0, 0);
        gt1.extend(blob(&mut r, &[11, 21], 0, 3)); // calibration images only: must not be learned
        let bg = blob(&mut r, &ids, BG, 2);
        let t1 = task(&root, "t1", gt1.clone(), bg.clone());
        let t2 = task(&root, "t2", blob(&mut r, &ids, 20, 1), vec![]); // old label BG not needed again
        let out = root.join("out");
        let outs = out.to_str().unwrap();
        let mut seen = 0;
        let m = train(outs, &[&t1, &t2], cfg, |_, _| seen += 1).unwrap();
        let at = |ax: usize| -> Vec<f32> { (0..8).map(|k| (k == ax) as u8 as f32 * 8f32.sqrt()).collect() };
        assert_eq!((m.predict(&at(0)), m.predict(&at(1)), m.predict(&at(2))), (0, 20, BG), "old and new labels usable");
        assert_ne!(m.predict(&at(3)), 0, "calibration rows were learned");
        assert_eq!(seen, 2);
        for i in 1..=2 {
            assert!(std::fs::read(out.join(format!("memory_inc{i}.bin"))).unwrap().starts_with(b"KFM1"));
        }
        // rejections
        let bad = |res: Result<Mem, String>, why: &str| assert!(res.is_err(), "{why}");
        bad(train(outs, &[&t1], cfg, |_, _| {}), "existing output dir");
        let o = |n: &str| root.join(n).to_str().unwrap().to_string();
        bad(train(&o("old"), &[&t1, &t1], cfg, |_, _| {}), "old class again in task 2");
        let mut future = gt1.clone();
        future.extend(blob(&mut r, &ids, 20, 1));
        let tf = task(&root, "tf", future, bg.clone());
        bad(train(&o("o1"), &[&tf], cfg, |_, _| {}), "future label");
        let mut cal_future = gt1.clone();
        cal_future.extend(blob(&mut r, &[11], 20, 1));
        let tc = task(&root, "tc", cal_future, bg.clone());
        bad(train(&o("o2"), &[&tc], cfg, |_, _| {}), "future label in calibration rows");
        let wide: Vec<_> = blob(&mut r, &ids, 20, 1).into_iter().map(|(a, b, mut p)| (p.push(0.0), (a, b, p)).1).collect();
        let tw = task(&root, "tw", wide, vec![]);
        bad(train(&o("o3"), &[&t1, &tw], cfg, |_, _| {}), "wrong dimension");
        let tn = task(&root, "tn", gt1.clone(), vec![]);
        bad(train(&o("o4"), &[&tn], cfg, |_, _| {}), "no BG at first");
        let tz = task(&root, "tz", vec![], bg);
        bad(train(&o("o5"), &[&t1, &tz], cfg, |_, _| {}), "no foreground at task 2");
        assert!(root.join("o3/memory_inc1.bin").exists() && !root.join("o3/memory_inc2.bin").exists(), "task 1 survives task 2 failing");
        assert!(!root.join("o1").exists(), "failed first task must not create the output dir");
        // resume from the task-1 boundary matches the one-shot run byte for byte
        let part = o("part");
        train(&part, &[&t1], cfg, |_, _| {}).unwrap();
        let first = std::fs::read(root.join("part/memory_inc1.bin")).unwrap();
        run(&part, &[&t2], cfg, Some((1, &part)), |_, _| {}).unwrap();
        for f in ["memory_inc1.bin", "memory_inc2.bin", "resume_inc2.kfc"] {
            assert_eq!(std::fs::read(root.join("part").join(f)).unwrap(), std::fs::read(out.join(f)).unwrap(), "{f}: resumed == one-shot");
        }
        assert_eq!(std::fs::read(root.join("part/memory_inc1.bin")).unwrap(), first, "task 1 untouched");
        bad(run(&part, &[&t2], cfg, Some((1, &part)), |_, _| {}), "resume would overwrite");
        bad(run(&o("o6"), &[&t1], cfg, Some((1, &part)), |_, _| {}), "task 1 classes are not new at task 2");
        let _ = std::fs::remove_dir_all(&root);
    }
}
