//! Grade experiment: teach letters, then digits, as pictures and sounds tied to the symbol (text).
//! Exams use unseen fonts and unseen speakers after each grade, before and after sleep.
//! Questions: does the keyframe model forget less than a backprop MLP? Can it match picture to sound?
//! Does sleep shrink memory (fewer bits) without hurting exams?
//!
//! Usage: cargo run --release -- [enc] (N | val | sweep)
//!   N       exam results, N seeds, Config::default (trains on train+val; seed 0 prints details)
//!   val     same report on the val split (trains on train only) - for development
//!   sweep   tune Config on the val split only
//!   enc     features = frozen learned encoder (GPU), trained on grade-0 letters only, instead of raw input
//!   ssl     with enc: self-supervised SimCLR encoder (no labels), with projection head unless `nohead`
//!   cooc    with enc: picture+sound encoders trained together on co-occurring pairs (no symbol names)
//!   center  with enc: center embeddings on the grade-0 training mean (hubness fix)
//!   names=K few names: the learner is told the name of only K training samples per symbol per modality.
//!           Memory and baselines learn from those alone; with `cooc`, the encoder adds a SupCon term on them
//!           (add `nonameloss` to train the encoder on co-occurrence only).
//!   qimg=X  q_bits for the image memory only (default: Config::q_bits)
//!   errbits=X  bits per wrong label in sleep's MDL (0 = log2(#labels); larger = discriminative sleep)
//!   emnist  real handwriting (EMNIST letters then digits, official test split as exam), image only
//!   speech  real voices: espeak letters, then Speech Commands digits (official speaker-disjoint test), audio only
//!   concept [val|N]  shared concept layer: digits as Latin/Devanagari glyphs and English/Hindi speech (src/concept.rs)

use keyframe::{audio, baseline, data, encoder, model};

use data::{Grade, PIXELS, Sample, Split};
use model::{Config, Model, Rng};
use std::collections::HashMap;
use std::time::Instant;

const MLP_EPOCHS: usize = 15;
const SWEEP_SEEDS: u64 = 2;
/// Margins (bits) below which recognition consults episodic memory; fixed before any result was seen.
const EPISODE_MARGINS: [f32; 5] = [0.0, 16.0, 64.0, 256.0, f32::INFINITY];
/// Margin chosen on val in stage 11, and the replay fractions kept in the pruning test (fixed before running).
const EPISODE_MARGIN: f32 = 256.0;
const EPISODE_KEEP: [f32; 4] = [0.05, 0.10, 0.25, 1.0];

type Set = (&'static str, Vec<Vec<Sample>>, usize, Vec<String>);

struct Modality<'a> {
    name: &'static str,
    samples: &'a [Vec<Sample>], // per grade
    groups: &'a [String],
    kf: Model,
    base: Option<Baselines>, // exam runs only
}

/// Reference learners fed the same lessons in the same order.
struct Baselines {
    mlp: baseline::Mlp,       // backprop, no replay: forgets by design
    ncm_raw: baseline::Ncm,   // class mean of the input features (raw or embedding): never forgets
    ncm_code: baseline::Ncm,  // class mean of the keyframe model's sparse code: ablates growth + sleep
    knn: baseline::Knn,       // 1-NN over every training input
}

impl Modality<'_> {
    fn split(&self, gi: usize, which: Split) -> Vec<&Sample> {
        self.samples[gi].iter().filter(|s| data::split_of(self.groups, &s.group) == which).collect()
    }
}

fn groups_of(samples: &[Vec<Sample>]) -> Vec<String> {
    let mut g: Vec<String> = samples.iter().flatten().map(|s| s.group.clone()).collect();
    g.sort();
    g.dedup();
    g
}

/// `f` over `items` on all cores, results in input order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let chunk = items.len().div_ceil(threads).max(1);
    let f = &f;
    std::thread::scope(|sc| {
        let hs: Vec<_> = items.chunks(chunk).map(|part| sc.spawn(move || part.iter().map(f).collect::<Vec<R>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

fn accuracy(pred: impl Fn(&[f32]) -> Option<usize> + Sync, s: &[&Sample]) -> f32 {
    par_map(s, |x| pred(&x.px) == Some(x.label)).iter().filter(|&&ok| ok).count() as f32 / s.len().max(1) as f32 * 100.0
}

fn shuffle<T>(v: &mut [T], r: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, r.below(i + 1));
    }
}

fn avg(b: &[f32]) -> f32 {
    b.iter().sum::<f32>() / b.len().max(1) as f32
}

/// Picture -> sound: for each held-out picture, pick its sound from one held-out clip per known symbol.
fn match_picture_to_sound(img: &Modality, aud: &Modality, upto: usize, eval: Split, rng: &mut Rng) -> f32 {
    let mut clips: HashMap<usize, Vec<&Sample>> = HashMap::new();
    for gi in 0..=upto {
        for s in aud.split(gi, eval) {
            clips.entry(s.label).or_default().push(s);
        }
    }
    let mut labels: Vec<usize> = clips.keys().copied().collect();
    labels.sort(); // HashMap order is random per process; sort so seeds reproduce
    let (mut hit, mut n) = (0, 0);
    for gi in 0..=upto {
        for pic in img.split(gi, eval) {
            let Some(guess) = img.kf.predict(&pic.px) else { continue };
            let cands: Vec<&Sample> = labels.iter().map(|l| clips[l][rng.below(clips[l].len())]).collect();
            // Prefer clips the ear also hears as `guess`; raw similarity only breaks ties (it is not comparable across clips).
            let score = |c: &Sample| ((aud.kf.predict(&c.px) == Some(guess)) as u8, aud.kf.similarity_to(&c.px, guess));
            let pick = cands.iter().map(|c| (score(c), c)).max_by(|a, b| a.0.0.cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1))).map(|x| x.1);
            hit += pick.is_some_and(|c| c.label == pic.label) as usize;
            n += 1;
        }
    }
    hit as f32 / n.max(1) as f32 * 100.0
}

/// The k samples per symbol whose names the learner is told: a seeded random pick among `train`.
fn named<'a>(train: &[&'a Sample], k: usize, seed: u64) -> Vec<&'a Sample> {
    let mut by: std::collections::BTreeMap<usize, Vec<&'a Sample>> = std::collections::BTreeMap::new();
    for &s in train {
        by.entry(s.label).or_default().push(s);
    }
    let mut r = Rng::new(seed ^ 0x4A_3E5);
    let mut out = Vec::new();
    for v in by.values_mut() {
        shuffle(v, &mut r);
        out.extend(v.iter().take(k).copied());
    }
    out
}

/// Val runs train on Train; exam runs train on Train+Val. Exam groups never train anything.
fn trains_on(eval: Split, sp: Split) -> bool {
    sp == Split::Train || (eval == Split::Exam && sp == Split::Val)
}

/// One full run, scored on `eval` (Val: train on Train; Exam: train on Train+Val).
/// Returns (metric, value) in a fixed order so seeds line up.
/// `q_img`: overrides `q_bits` for the image memory only (images need more keyframes than sounds).
fn run(seed: u64, cfg: Config, grades: &[Grade], sets: &[Set], eval: Split, names: Option<usize>, q_img: Option<f32>, verbose: bool, with_baselines: bool) -> Vec<(String, f32)> {
    let n_out = grades.iter().map(|g| g.first_label + g.chars.len()).max().unwrap();
    let mut mods: Vec<Modality> = sets
        .iter()
        .enumerate()
        .map(|(i, (name, samples, dim, groups))| {
            let s = seed * 10 + i as u64 + 7;
            let base = with_baselines.then(|| Baselines {
                mlp: baseline::Mlp::new(*dim, 256, n_out, s),
                ncm_raw: baseline::Ncm::new(n_out, *dim),
                ncm_code: baseline::Ncm::new(n_out, cfg.d),
                knn: baseline::Knn::default(),
            });
            let cfg = if *name == "image" { Config { q_bits: q_img.unwrap_or(cfg.q_bits), ..cfg } } else { cfg };
            Modality { name, samples, groups, kf: Model::new(cfg, *dim, s), base }
        })
        .collect();
    let mut rng = Rng::new(seed + 42);
    let mut out: Vec<(String, f32)> = Vec::new();
    let glyphs: Vec<char> = grades.iter().flat_map(|g| g.chars.clone()).collect();

    for (gi, g) in grades.iter().enumerate() {
        if verbose {
            println!("== grade {gi}: {} ==", g.name);
        }
        for m in mods.iter_mut() {
            let (samples, groups) = (m.samples, m.groups); // copy the refs so `m` stays free to mutate
            let mut train: Vec<&Sample> = samples[gi].iter().filter(|s| trains_on(eval, data::split_of(groups, &s.group))).collect();
            if let Some(k) = names {
                train = named(&train, k, seed); // same pick as the encoder's named set (same list, same seed)
            }
            shuffle(&mut train, &mut rng);
            let bits: Vec<f32> = train.iter().map(|s| m.kf.learn(&s.px, s.label)).collect();
            let half = bits.len() / 2;
            if let Some(b) = m.base.as_mut() {
                for s in &train {
                    b.ncm_raw.add(&s.px, s.label);
                    b.ncm_code.add_sparse(&m.kf.expand(&s.px), s.label);
                    b.knn.add(&s.px, s.label);
                }
                for _ in 0..MLP_EPOCHS {
                    shuffle(&mut train, &mut rng);
                    for s in &train {
                        b.mlp.step(&s.px, s.label, 0.01);
                    }
                }
            }
            if verbose {
                println!("{:<5} learned {} | surprise bits/item {:.0} -> {:.0}", m.name, train.len(), avg(&bits[..half]), avg(&bits[half..]));
            }
        }
        for phase in ["class", "sleep"] {
            if phase == "sleep" {
                for m in mods.iter_mut() {
                    let r = m.kf.sleep();
                    if verbose {
                        let kb = |b: f32| b / 8192.0;
                        println!(
                            "{:<5} sleep {}: keyframes {} -> {} (merged {}, dropped {}) | total {:.0} -> {:.0} KB (model {:.0} -> {:.0}, data {:.0} -> {:.0})",
                            m.name, if r.accepted { "kept" } else { "ROLLED BACK" }, r.frames_before, m.kf.keyframes(), r.merges, r.dropped,
                            kb(r.before.total()), kb(r.after.total()), kb(r.before.model), kb(r.after.model), kb(r.before.data), kb(r.after.data)
                        );
                    }
                    out.push((format!("g{gi} {} keyframes after sleep", m.name), m.kf.keyframes() as f32));
                }
            }
            for m in &mods {
                for (ei, eg) in grades.iter().enumerate().take(gi + 1) {
                    let test = m.split(ei, eval);
                    out.push((format!("g{gi} {} {} keyframe after {phase}", m.name, eg.name), accuracy(|x| m.kf.predict(x), &test)));
                    if let (Some(b), "sleep") = (&m.base, phase) {
                        let small = b.knn.subsample(m.kf.keyframes(), &mut Rng::new(seed + 99));
                        out.push((format!("g{gi} {} {} 1-nn, keyframe budget", m.name, eg.name), accuracy(|x| small.predict(x), &test)));
                    }
                    if let (Some(b), "class") = (&m.base, phase) {
                        let tag = |t: &str| format!("g{gi} {} {} {t}", m.name, eg.name);
                        out.push((tag("mlp"), accuracy(|x| Some(b.mlp.predict(x)), &test)));
                        out.push((tag("ncm input"), accuracy(|x| b.ncm_raw.predict(x), &test)));
                        out.push((tag("ncm sparse code"), accuracy(|x| b.ncm_code.predict_sparse(&m.kf.expand(x)), &test)));
                        out.push((tag("1-nn input"), accuracy(|x| b.knn.predict(x), &test)));
                    }
                }
            }
            if mods.len() > 1 {
                out.push((format!("g{gi} picture->sound after {phase}"), match_picture_to_sound(&mods[0], &mods[1], gi, eval, &mut rng)));
            }
            // Keyframes + episodic fallback for close calls (final grade, after sleep, reference runs only).
            if with_baselines && phase == "sleep" && gi + 1 == grades.len() {
                for m in &mods {
                    let test: Vec<&Sample> = (0..grades.len()).flat_map(|ei| m.split(ei, eval)).collect();
                    for margin in EPISODE_MARGINS {
                        let preds: Vec<(Option<usize>, bool)> = par_map(&test, |s| m.kf.predict_with_episodes(&s.px, margin));
                        let acc = preds.iter().zip(&test).filter(|((p, _), s)| *p == Some(s.label)).count() as f32 / test.len().max(1) as f32 * 100.0;
                        let routed = preds.iter().filter(|(_, e)| *e).count() as f32 / test.len().max(1) as f32 * 100.0;
                        out.push((format!("g{gi} {} all keyframe+episodes m={margin}", m.name), acc));
                        out.push((format!("g{gi} {} all % routed to episodes m={margin}", m.name), routed));
                    }
                    // Pruned episodic store at the val-chosen margin: boundary (smallest-margin) vs random episodes.
                    for frac in EPISODE_KEEP {
                        for how in [model::Pick::Boundary, model::Pick::Random, model::Pick::Coverage, model::Pick::Errors] {
                            let sub = m.kf.episode_subset(frac, how, seed + 7);
                            let acc = accuracy(|x| m.kf.predict_with_episodes_in(x, EPISODE_MARGIN, Some(&sub)).0, &test);
                            out.push((format!("g{gi} {} all episodes kept {:.0}% {how:?}", m.name, frac * 100.0), acc));
                        }
                    }
                }
            }
        }
    }

    if verbose {
        // Top confusions: separates real forgetting from look-alikes (O/0) and sound-alikes (M/N).
        for m in &mods {
            let mut conf: HashMap<(char, char), usize> = HashMap::new();
            for gi in 0..grades.len() {
                for s in m.split(gi, eval) {
                    if let Some(p) = m.kf.predict(&s.px).filter(|&p| p != s.label) {
                        *conf.entry((glyphs[s.label], glyphs[p])).or_insert(0) += 1;
                    }
                }
            }
            let mut conf: Vec<_> = conf.into_iter().collect();
            conf.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            println!("{} top confusions (true, predicted): {:?}", m.name, &conf[..conf.len().min(8)]);
        }
        println!();
    }
    out
}

/// Run every (cfg, seed) job, `par` at a time (each run also uses threads inside sleep). Seed s uses sets[s].
fn run_all(jobs: &[(Config, u64)], grades: &[Grade], sets: &[&[Set]], eval: Split, names: Option<usize>, q_img: Option<f32>, with_baselines: bool, par: usize) -> Vec<Vec<(String, f32)>> {
    let mut out = Vec::new();
    for batch in jobs.chunks(par) {
        out.extend(std::thread::scope(|s| {
            let hs: Vec<_> = batch
                .iter()
                .map(|&(cfg, seed)| s.spawn(move || run(seed, cfg, grades, sets[seed as usize], eval, names, q_img, with_baselines && seed == 0, with_baselines)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        }));
    }
    out
}

#[derive(Clone, Copy, Debug)]
enum Features {
    Raw,
    /// One encoder per modality trained alone: SupCon (teacher labels) or SimCLR (no labels).
    Alone(encoder::Objective, bool),
    /// Both encoders trained together on co-occurring picture+sound pairs; no symbol names.
    Cooccurrence,
}

/// Replace every sample by its embedding from frozen encoders trained on grade-0 (letters) samples of the
/// splits `eval` may train on. Later grades are a transfer test: the encoders never see them.
/// `center`: subtract the mean embedding of the grade-0 training samples, then renormalize. A standard fix for
/// hubness, where a few points sit near the middle of the space and become everyone's nearest neighbour.
/// `named_k`: with `Cooccurrence`, also train on the names of k samples per symbol (see `named`).
fn embed_sets(sets: &[Set], eval: Split, feat: Features, center: bool, named_k: Option<usize>, seed: u64) -> Vec<Set> {
    fn grade0<'a>((_, samples, _, groups): &'a Set, eval: Split) -> Vec<&'a Sample> {
        samples[0].iter().filter(|s| trains_on(eval, data::split_of(groups, &s.group))).collect()
    }
    let letters = |set: &'static str| grade0(sets.iter().find(|x| x.0 == set).unwrap(), eval);
    let t = Instant::now();
    let encs: Vec<encoder::Encoder> = match feat {
        Features::Cooccurrence => {
            assert!(sets.len() == 2 && (sets[0].0, sets[1].0) == ("image", "audio"), "cooc needs both image and audio (not available with emnist)");
            let (li, la) = (letters("image"), letters("audio"));
            let (ni, na) = named_k.map_or((Vec::new(), Vec::new()), |k| (named(&li, k, seed), named(&la, k, seed)));
            let (ie, ae, loss) = encoder::train_cooccurrence(&li, &la, &ni, &na, seed).expect("encoder training failed");
            println!("seed {seed} co-occurrence encoders (+{} / {} named): final loss {loss:.3}, {:.1}s", ni.len(), na.len(), t.elapsed().as_secs_f32());
            vec![ie, ae]
        }
        Features::Alone(obj, head) => sets
            .iter()
            .map(|set| {
                let (h, w, kind) = match set.0 {
                    "image" => (data::SIDE, data::SIDE, encoder::Kind::Image),
                    _ => (audio::FRAMES, audio::MELS, encoder::Kind::Audio),
                };
                let (enc, loss) = encoder::train(&letters(set.0), h, w, kind, obj, head, seed).expect("encoder training failed");
                println!("seed {seed} {} encoder ({obj:?}, head {head}): final loss {loss:.3}, {:.1}s", set.0, t.elapsed().as_secs_f32());
                enc
            })
            .collect(),
        Features::Raw => unreachable!("raw features are not embedded"),
    };
    sets.iter()
        .zip(&encs)
        .map(|((name, samples, _, groups), enc)| {
            let mut emb: Vec<Vec<Sample>> = samples
                .iter()
                .map(|g| {
                    let xs: Vec<&[f32]> = g.iter().map(|s| s.px.as_slice()).collect();
                    let e = enc.embed(&xs).expect("embedding failed");
                    e.into_iter().zip(g).map(|(px, s)| Sample { px, label: s.label, group: s.group.clone() }).collect()
                })
                .collect();
            if center {
                let seen: Vec<&Sample> = emb[0].iter().filter(|s| trains_on(eval, data::split_of(groups, &s.group))).collect();
                let mean: Vec<f32> = (0..encoder::EMBED).map(|d| seen.iter().map(|s| s.px[d]).sum::<f32>() / seen.len() as f32).collect();
                for s in emb.iter_mut().flatten() {
                    for (v, m) in s.px.iter_mut().zip(&mean) {
                        *v -= m;
                    }
                    let n = s.px.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                    s.px.iter_mut().for_each(|v| *v /= n);
                }
            }
            (*name, emb, encoder::EMBED, groups.clone())
        })
        .collect()
}

/// Mean of the final-grade, after-sleep recognition metrics (every modality, every grade).
fn final_score(r: &[(String, f32)], last: usize) -> f32 {
    let v: Vec<f32> = r.iter().filter(|(n, _)| n.starts_with(&format!("g{last} ")) && n.ends_with("keyframe after sleep")).map(|x| x.1).collect();
    avg(&v)
}

fn metric(r: &[(String, f32)], name: &str) -> f32 {
    r.iter().find(|(n, _)| n == name).map_or(f32::NAN, |x| x.1)
}

fn print_table(runs: &[Vec<(String, f32)>], eval: Split) {
    println!("{:<44} {:>7} {:>7} {:>7}", format!("metric ({eval:?} split, %)"), "mean", "min", "max");
    for (i, (name, _)) in runs[0].iter().enumerate() {
        let v: Vec<f32> = runs.iter().map(|r| r[i].1).collect();
        let (lo, hi) = (v.iter().cloned().fold(f32::MAX, f32::min), v.iter().cloned().fold(f32::MIN, f32::max));
        println!("{name:<44} {:>7.1} {lo:>7.1} {hi:>7.1}", avg(&v));
    }
}

fn main() {
    let t = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "concept") {
        return keyframe::concept::main(&args[1..]);
    }
    if args.first().is_some_and(|a| a == "manifold") {
        return keyframe::manifold::main(&args[1..]);
    }
    let flag = |f: &str| args.iter().any(|a| a == f);
    let feat = match (flag("enc"), flag("cooc"), flag("ssl")) {
        (false, ..) => Features::Raw,
        (true, true, _) => Features::Cooccurrence,
        (true, false, true) => Features::Alone(encoder::Objective::SimClr, !flag("nohead")),
        (true, false, false) => Features::Alone(encoder::Objective::SupCon, false),
    };
    let enc = !matches!(feat, Features::Raw);
    let names: Option<usize> = args.iter().find_map(|a| a.strip_prefix("names=")).map(|k| k.parse().expect("names=K needs a number"));
    let q_img: Option<f32> = args.iter().find_map(|a| a.strip_prefix("qimg=")).map(|q| q.parse().expect("qimg=X needs a number"));
    let error_bits: f32 = args.iter().find_map(|a| a.strip_prefix("errbits=")).map_or(Config::default().error_bits, |q| q.parse().expect("errbits=X needs a number"));
    let cfg0 = Config { error_bits, ..Config::default() };
    let mode = args
        .iter()
        .find(|a| !["enc", "ssl", "nohead", "cooc", "center", "nonameloss", "emnist", "speech"].contains(&a.as_str()) && !a.starts_with("names=") && !a.starts_with("qimg=") && !a.starts_with("errbits="))
        .cloned()
        .unwrap_or_else(|| "1".into());
    let grades = data::grades();
    let sources: Vec<(&'static str, Vec<Vec<Sample>>, usize)> = if flag("emnist") {
        // Real handwriting benchmark: letters then digits, image only (EMNIST has no audio).
        let split = |gi: usize| if gi == 0 { "letters" } else { "digits" };
        vec![("image", grades.iter().enumerate().map(|(gi, g)| keyframe::emnist::load(split(gi), g, 0)).collect(), PIXELS)]
    } else if flag("speech") {
        // Real voices: synthetic letters (grade 0), then Speech Commands digits (grade 1), audio only.
        vec![("audio", vec![audio::load(&grades[0]), audio::load_speech_commands(&grades[1], 0)], audio::DIM)]
    } else {
        vec![
            ("image", grades.iter().map(data::load).collect::<Vec<_>>(), PIXELS),
            ("audio", grades.iter().map(audio::load).collect::<Vec<_>>(), audio::DIM),
        ]
    };
    let raw: Vec<Set> = sources
    .into_iter()
    .map(|(n, s, d)| {
        let g = groups_of(&s);
        (n, s, d, g)
    })
    .collect();
    for (name, _, _, groups) in &raw {
        let count = |sp| groups.iter().filter(|g| data::split_of(groups, g) == sp).count();
        println!("{name}: {} groups = {} train, {} val, {} exam", groups.len(), count(Split::Train), count(Split::Val), count(Split::Exam));
    }
    let last = grades.len() - 1;
    let (eval, seeds) = match mode.as_str() {
        "sweep" | "val" => (Split::Val, SWEEP_SEEDS),
        n => (Split::Exam, n.parse().expect("mode must be a seed count, 'val' or 'sweep'")),
    };
    let embedded: Vec<Vec<Set>> = if enc { (0..seeds).map(|s| embed_sets(&raw, eval, feat, flag("center"), names.filter(|_| !flag("nonameloss")), s)).collect() } else { Vec::new() };
    let sets: Vec<&[Set]> = (0..seeds as usize).map(|s| if enc { embedded[s].as_slice() } else { raw.as_slice() }).collect();
    println!("features: {feat:?}, center {}, names {names:?} (encoder name loss {}) | data ready in {:.1}s\n", flag("center"), !flag("nonameloss"), t.elapsed().as_secs_f32());

    if mode == "sweep" {
        let base = Config::default();
        let mut cfgs = Vec::new();
        // Raw features, round 1: prior {0.25,1,4} x vigilance {0.45,0.55,0.65} x q_bits {3,6,12}: best at the q_bits=12
        // edge, prior 1 > 0.25 > 4, vigilance nearly flat. Round 2 (below) extends past that edge; best stayed (1, 0.65, 12).
        for &prior_strength in &[0.5, 1.0] {
            for &vigilance in &[0.65, 0.75] {
                for &q_bits in &[12.0, 24.0, 48.0] {
                    cfgs.push(Config { prior_strength, vigilance, q_bits, ..base });
                }
            }
        }
        let jobs: Vec<(Config, u64)> = cfgs.iter().flat_map(|&c| (0..seeds).map(move |s| (c, s))).collect();
        println!("sweep: {} configs x {seeds} seeds on VAL split\n", cfgs.len());
        let res = run_all(&jobs, &grades, &sets, eval, names, q_img, false, 6);
        let mut rows: Vec<(Config, f32, f32, f32)> = cfgs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let rs = &res[i * seeds as usize..(i + 1) * seeds as usize];
                let score = avg(&rs.iter().map(|r| final_score(r, last)).collect::<Vec<_>>());
                let pts = avg(&rs.iter().map(|r| metric(r, &format!("g{last} picture->sound after sleep"))).collect::<Vec<_>>());
                let kfs = avg(&rs
                    .iter()
                    .map(|r| metric(r, &format!("g{last} image keyframes after sleep")) + metric(r, &format!("g{last} audio keyframes after sleep")))
                    .collect::<Vec<_>>());
                (c, score, pts, kfs)
            })
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("{:>6} {:>6} {:>6} | {:>10} {:>14} {:>10}", "prior", "vigil", "q_bits", "val acc %", "pic->sound %", "keyframes");
        for (c, score, pts, kfs) in &rows {
            println!("{:>6} {:>6} {:>6} | {score:>10.1} {pts:>14.1} {kfs:>10.0}", c.prior_strength, c.vigilance, c.q_bits);
        }
    } else {
        println!("{eval:?} run: {seeds} seed(s), {cfg0:?}\n");
        let jobs: Vec<(Config, u64)> = (0..seeds).map(|s| (cfg0, s)).collect();
        let runs = run_all(&jobs, &grades, &sets, eval, names, q_img, true, seeds as usize);
        print_table(&runs, eval);
    }
    println!("\ndone in {:.1}s", t.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_picks_k_per_symbol_deterministically() {
        let samples: Vec<Sample> = (0..30).map(|i| Sample { px: vec![i as f32], label: i % 3, group: format!("g{i}") }).collect();
        let refs: Vec<&Sample> = samples.iter().collect();
        let a = named(&refs, 2, 7);
        assert_eq!(a.len(), 6);
        for l in 0..3 {
            assert_eq!(a.iter().filter(|s| s.label == l).count(), 2);
        }
        let b = named(&refs, 2, 7);
        assert!(a.iter().zip(&b).all(|(x, y)| std::ptr::eq(*x, *y)), "same seed, same pick");
        assert_eq!(named(&refs, 50, 7).len(), 30, "k above the class size takes everything");
    }
}
