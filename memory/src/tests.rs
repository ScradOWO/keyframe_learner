//! Tests for the invariants in docs/memory.md, plus the code-length shortcut.
//! Authors: Atharva Keskar, Romit Basak, Darshan Kedari. Date: 2026-11-29. CS 7170 Advanced Perception.

use super::*;

const K: usize = 16;

/// Synthetic class data in K dims: each class has `modes` well-separated clusters with a few strong directions.
fn class_rows(label: usize, n: usize, modes: usize, seed: u64) -> Vec<(usize, Vec<f32>)> {
    let mut rng = Rng::new(seed ^ (label as u64 * 7919));
    let mut g = || {
        // sum of uniforms: close enough to Gaussian for these tests
        (0..6)
            .map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32)
            .sum::<f32>()
            - 3.0
    };
    let centres: Vec<Vec<f32>> = (0..modes)
        .map(|_| (0..K).map(|_| 6.0 * g()).collect())
        .collect();
    (0..n)
        .map(|i| {
            let c = &centres[i % modes];
            (
                label,
                c.iter()
                    .enumerate()
                    .map(|(d, m)| m + if d < 3 { 1.0 } else { 0.3 } * g())
                    .collect(),
            )
        })
        .collect()
}

/// Assemble a reproducible task for the specified classes.
fn task(labels: &[usize], n: usize, modes: usize, seed: u64) -> Task {
    Task {
        allowed: labels.to_vec(),
        rows: labels
            .iter()
            .flat_map(|&l| class_rows(l, n, modes, seed))
            .collect(),
    }
}

/// Query rows (K numbers plus a dropped squared length) from labelled rows.
fn queries(rows: &[(usize, Vec<f32>)]) -> Vec<f32> {
    rows.iter()
        .flat_map(|(_, x)| x.iter().copied().chain([0.5]))
        .collect()
}

/// Use a small test configuration with a selectable growth rule.
fn cfg(growth: Growth) -> Cfg {
    Cfg {
        k: K,
        r: 4,
        z: 3.0,
        q: 16.0,
        shrink: 30.0,
        growth,
        pool: 40,
    }
}

/// Compare the optimized score with its direct calculation.
#[test]
fn fast_bits_match_dense() {
    let mut rng = Rng::new(3);
    let pts: Vec<Vec<f32>> = class_rows(0, 120, 1, 5).into_iter().map(|r| r.1).collect();
    let k = fit(0, pts, 6, 1.0, 0.0, &mut rng);
    for (_, x) in class_rows(0, 5, 2, 9) {
        assert!(
            (k.bits(&x) - k.bits_fast(&x, dot(&x, &x))).abs() < 1e-3 * k.bits(&x).abs().max(1.0)
        );
    }
}

/// Reload and extend a task, then compare the original records byte for byte.
#[test]
fn frozen_keyframes_are_byte_identical_after_later_learning_and_sleep() {
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 1);
    m.learn_task(&task(&[0, 1, 2], 300, 3, 1)).unwrap();
    let before: Vec<Vec<u8>> = m.kfs.iter().map(Mem::record_bytes).collect();
    let state1 = m.state_bytes().unwrap();
    // a later task with new classes and more data of an old class (0), learned on a memory reloaded from disk
    let mut m2 = Mem::from_state_bytes(&state1).unwrap();
    let mut t2 = task(&[3, 4], 300, 2, 2);
    t2.allowed.push(0);
    t2.rows.extend(class_rows(0, 300, 3, 77));
    m2.learn_task(&t2).unwrap();
    assert!(
        m2.kfs.len() > before.len(),
        "the later task must add keyframes"
    );
    let after: Vec<Vec<u8>> = m2
        .kfs
        .iter()
        .take(before.len())
        .map(Mem::record_bytes)
        .collect();
    assert_eq!(before, after, "frozen keyframes changed");
    // and the saved state starts with the same records
    let state2 = m2.state_bytes().unwrap();
    let rec: usize = before.iter().map(|b| b.len()).sum();
    let tail1 = &state1[state1.len() - rec..];
    let head = 4 + 4 + 4 + 4 + 12 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 4 + 8 * N_CLASSES + 4;
    assert_eq!(&state2[head..head + rec], tail1);
}

/// Compare scores with and without the optional coefficient file.
#[test]
fn dropping_deltas_does_not_change_scores() {
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 4);
    let t = task(&[0, 1], 250, 2, 4);
    m.learn_task(&t).unwrap();
    assert!(
        m.kfs.iter().all(|k| k.coef.len() == k.ncoef),
        "deltas kept in memory after sleep"
    );
    let q = queries(&task(&[0, 1], 30, 2, 99).rows);
    let with = m.score(&q, 2);
    let without = Mem::from_state_bytes(&m.state_bytes().unwrap()).unwrap();
    assert!(without.kfs.iter().all(|k| k.coef.is_empty()));
    let s = without.score(&q, 2);
    assert_eq!(
        with.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // reattaching the deltas round-trips
    let mut back = Mem::from_state_bytes(&m.state_bytes().unwrap()).unwrap();
    back.load_deltas(&m.deltas_bytes()).unwrap();
    assert_eq!(back.deltas_bytes(), m.deltas_bytes());
}

/// Audit creation logs for a strict reduction in description length.
#[test]
fn keyframes_beyond_the_first_need_a_drop_in_total_bits() {
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 5);
    m.learn_task(&task(&[0, 1, 2, 3], 400, 4, 5)).unwrap();
    let firsts = m.log.iter().filter(|c| c.made == Made::First).count();
    assert_eq!(
        firsts, 4,
        "exactly one forced keyframe per class in the task"
    );
    for c in &m.log {
        match c.made {
            Made::First => {}
            Made::Pool | Made::Split => assert!(
                c.delta_bits < 0.0,
                "keyframe created without a drop in bits: {c:?}"
            ),
            Made::Gate => panic!("the gate must not create keyframes in dl mode"),
        }
    }
    assert!(
        m.kfs.len() > 4,
        "multi-mode classes should earn more than one keyframe each"
    );
}

/// Exercise both outcomes of the pool cost test.
#[test]
fn pool_candidate_that_does_not_pay_is_rejected_and_one_that_does_is_kept() {
    let c = cfg(Growth::Dl);
    let mut m = Mem::new(c, 0.1, 10, 6);
    let rows = class_rows(0, 400, 1, 6);
    m.per_label[0] = 440;
    let mut rng = Rng::new(1);
    let k = fit(
        0,
        rows.iter().map(|r| r.1.clone()).collect(),
        c.r,
        c.z,
        c.shrink,
        &mut rng,
    );
    m.kfs.push(k);
    // more points from the same cluster: already explained, a new keyframe only adds model bits
    let same: Vec<Vec<f32>> = class_rows(0, 40, 1, 6).into_iter().map(|r| r.1).collect();
    let cand = fit(0, same.clone(), c.r, c.z, c.shrink, &mut rng);
    assert!(m.pool_delta(&cand, &same, &[0]) >= 0.0);
    // points from a far-away cluster: a keyframe of their own saves far more than it costs
    let far: Vec<Vec<f32>> = class_rows(0, 40, 1, 6)
        .into_iter()
        .map(|r| r.1.iter().map(|v| v + 40.0).collect())
        .collect();
    let cand = fit(0, far.clone(), c.r, c.z, c.shrink, &mut rng);
    assert!(m.pool_delta(&cand, &far, &[0]) < 0.0);
    // end to end: a single tight cluster ends with one keyframe
    let mut m = Mem::new(c, 0.1, 10, 7);
    m.learn_task(&task(&[0], 500, 1, 8)).unwrap();
    assert_eq!(m.kfs.len(), 1);
}

/// Repeat scoring with different worker counts and check every seen class.
#[test]
fn scores_are_finite_and_deterministic_across_runs_and_threads() {
    let run = || {
        let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 9);
        m.learn_task(&task(&[0, 1, 2], 200, 2, 9)).unwrap();
        m
    };
    let (a, b) = (run(), run());
    assert_eq!(
        a.state_bytes().unwrap(),
        b.state_bytes().unwrap(),
        "same input and seed must give the same memory"
    );
    let q = queries(&task(&[0, 1, 2, 5], 25, 2, 10).rows);
    let s1 = a.score(&q, 1);
    let s8 = a.score(&q, 8);
    assert_eq!(
        s1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s8.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    for row in s1.chunks(N_CLASSES) {
        assert!(
            row[..3].iter().all(|v| v.is_finite()),
            "seen classes must score finite"
        );
        assert!(
            row[3..].iter().all(|v| *v == f32::NEG_INFINITY),
            "unseen classes must be -inf"
        );
    }
}

/// Refuse labels absent from the declared task split.
#[test]
fn a_task_cannot_contain_labels_outside_its_classes() {
    let mut t = task(&[0, 1], 50, 1, 11);
    t.allowed = vec![0];
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 11);
    assert!(m.learn_task(&t).is_err());
    // and the file parser refuses it before learning starts
    let mut b = b"TSK1".to_vec();
    put_u64(&mut b, 1);
    put_u32(&mut b, K as u32);
    put_u32(&mut b, 1);
    put_u32(&mut b, 0);
    put_u32(&mut b, 21);
    put_f32s(&mut b, &[0.0; K]);
    assert!(parse_task(&b).is_err());
}

/// Check that the fixed-growth ablation never adds a second patch.
#[test]
fn one_keyframe_per_class_mode_keeps_one() {
    let mut m = Mem::new(cfg(Growth::One), 0.1, 10, 12);
    m.learn_task(&task(&[0, 1], 300, 3, 12)).unwrap();
    assert_eq!(m.kfs.len(), 2);
}

/// Require correct labels on separated synthetic clusters.
#[test]
fn memory_classifies_its_classes() {
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 13);
    m.learn_task(&task(&[0, 1, 2, 3], 300, 2, 13)).unwrap();
    let test = task(&[0, 1, 2, 3], 50, 2, 13).rows;
    let s = m.score(&queries(&test), 4);
    let ok = s
        .chunks(N_CLASSES)
        .zip(&test)
        .filter(|(row, (l, _))| {
            let best = (0..N_CLASSES)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap();
            best == *l
        })
        .count();
    assert!(ok as f32 / test.len() as f32 > 0.95);
}

/// Check the routing statistic on training members.
#[test]
fn gate_z_scores_are_finite_and_members_sit_inside_their_gate() {
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 14);
    m.learn_task(&task(&[0, 1], 300, 2, 14)).unwrap();
    assert!(m.kfs.iter().all(|k| k.cmean.is_finite() && k.csd > 0.0));
    let test = task(&[0, 1], 100, 2, 14).rows;
    let (s, z) = m.score_z(&queries(&test), 3);
    assert_eq!(
        s,
        m.score(&queries(&test), 1),
        "score_z must give the same scores as score"
    );
    let own: Vec<f32> = z
        .chunks(N_CLASSES)
        .zip(&test)
        .map(|(row, (l, _))| row[*l])
        .collect();
    assert!(own.iter().all(|v| v.is_finite()));
    let inside = own.iter().filter(|v| **v >= -3.0).count() as f32 / own.len() as f32;
    assert!(
        inside > 0.9,
        "only {inside} of fresh rows from the same classes fall inside a gate"
    );
    // a class with no keyframe has no z-score
    assert!(z.chunks(N_CLASSES).all(|row| row[5] == f32::NEG_INFINITY));
}

/// Test compatibility with states saved before gate statistics were added.
#[test]
fn version_one_state_files_still_load_without_statistics() {
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 15);
    m.learn_task(&task(&[0, 1], 300, 2, 15)).unwrap();
    let v2 = m.state_bytes().unwrap();
    // rewrite as version 1: drop cmean and csd (8 bytes) from every record
    let head = 4 + 4 + 4 + 4 + 12 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 4 + 8 * N_CLASSES + 4;
    let mut v1 = v2[..head].to_vec();
    v1[4..8].copy_from_slice(&1u32.to_le_bytes());
    let mut pos = head;
    for k in &m.kfs {
        let rec = Mem::record_bytes(k);
        v1.extend(&rec[..24]);
        v1.extend(&rec[32..]);
        pos += rec.len();
    }
    assert_eq!(pos, v2.len());
    let old = Mem::from_state_bytes(&v1).unwrap();
    assert!(old.kfs.iter().all(|k| k.cmean.is_nan()));
    let q = queries(&task(&[0, 1], 20, 2, 15).rows);
    assert_eq!(
        old.score(&q, 2),
        m.score(&q, 2),
        "statistics must not change the scores"
    );
}

/// Sample frozen models and classify their synthetic members.
#[test]
fn pseudo_examples_come_from_the_keyframes_and_are_classified_as_their_class() {
    let mut m = Mem::new(cfg(Growth::Dl), 0.1, 10, 16);
    m.learn_task(&task(&[0, 1, 2], 300, 2, 16)).unwrap();
    let rows = m.sample(100, 3);
    assert_eq!(
        rows,
        m.sample(100, 3),
        "sampling must be deterministic for a seed"
    );
    for l in 0..3 {
        let n = rows.iter().filter(|(c, _)| *c == l).count();
        assert!((90..=110).contains(&n), "class {l} got {n} rows");
    }
    // the memory labels its own pseudo-examples as their class
    let s = m.score(&queries(&rows), 2);
    let ok = s
        .chunks(N_CLASSES)
        .zip(&rows)
        .filter(|(row, (l, _))| {
            (0..N_CLASSES)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap()
                == *l
        })
        .count();
    assert!(ok as f32 / rows.len() as f32 > 0.9);
    // the deltas play no part
    let mut light = Mem::from_state_bytes(&m.state_bytes().unwrap()).unwrap();
    light.kfs.iter_mut().for_each(|k| k.coef.clear());
    assert_eq!(light.sample(100, 3), rows);
}
