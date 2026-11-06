//! Shared concept layer: one digit, four forms. The digit 7 is the glyph "7" (Latin), the glyph "७" (Devanagari),
//! the English clip "seven" and the Hindi clip "सात". Can a learner find that these are one thing from co-occurrence
//! alone, including for pairs of forms it never saw together?
//!
//! - Recognition per form: a keyframe memory (model::Model, Config::default, sleep once) on raw input
//!   (28x28 glyph / 32x24 log-mel). It is told form-local category IDs for NAMES samples per digit. The IDs are a
//!   random permutation per form, so "Latin ID 3" and "Hindi ID 3" mean nothing to each other.
//! - Teacher: presents pairs of forms of the same digit, only of the SHOWN pair types. NEVER types are asserted out.
//! - Hub: counts co-occurrence of (form, ID) nodes, links mutual-best partners with PMI >= MIN_PMI bits, then takes
//!   the transitive closure (union-find). A concept = one connected component.
//! - Baselines: direct pairs only (PMI between the two nodes, no closure) and the hub on shuffled pairs.
//!
//! Run: cargo run --release -- concept [val|N]

use crate::audio;
use crate::data::{self, Sample, Split};
use crate::model::{Config, Model, Rng};
use ab_glyph::{Font, FontVec};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

pub const FORMS: [&str; 4] = ["latin", "devanagari", "english", "hindi"];
const LAT: usize = 0;
const DEV: usize = 1;
const ENG: usize = 2;
const HIN: usize = 3;
/// Unordered pair types (smaller form index first). Every type is in exactly one list.
pub const SHOWN: [(usize, usize); 4] = [(LAT, ENG), (LAT, DEV), (DEV, HIN), (ENG, HIN)];
pub const NEVER: [(usize, usize); 2] = [(DEV, ENG), (LAT, HIN)];
const HINDI: [&str; 10] = ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ"];

// Settings fixed before any run.
const NAMES: usize = 20; // named samples per digit per form (stage 9's best k)

/// NAMES, or the CONCEPT_NAMES environment variable (for the names-budget curve).
fn names() -> usize {
    std::env::var("CONCEPT_NAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(NAMES)
}
const PAIRS_PER_TYPE: usize = 2000; // teaching pairs per shown pair type
const MIN_COUNT: f32 = 5.0; // a link needs at least this many co-occurrences
const MIN_PMI: f32 = 1.0; // ... and at least this PMI, in bits

pub type Node = (usize, usize); // (form, form-local category ID)

pub struct Form {
    pub name: &'static str,
    pub samples: Vec<Sample>, // label = digit 0-9 (the world's truth; the learner never sees it)
    pub groups: Vec<String>,
    pub dim: usize,
}

fn norm(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Val runs train on Train; exam runs train on Train+Val (same rule as the main pipeline).
fn trains_on(eval: Split, sp: Split) -> bool {
    sp == Split::Train || (eval == Split::Exam && sp == Split::Val)
}

/// (group, path) for every outline font with all ten Devanagari digits. There are few families, so group = style
/// (weight): exams hold out whole weights, not families (Kaithi/Mahajani fonts carry Devanagari digits too).
pub fn devanagari_fonts() -> Vec<(String, String)> {
    let out = std::process::Command::new("fc-list")
        .args([":charset=966 967 968 969 96a 96b 96c 96d 96e 96f", "--format", "%{style[0]}|%{file}\n"])
        .output()
        .expect("fc-list not found");
    let mut v: Vec<(String, String)> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once('|'))
        .filter(|(_, f)| f.ends_with(".ttf") || f.ends_with(".otf"))
        .map(|(st, f)| (st.split_whitespace().next().unwrap_or(st).to_lowercase(), f.to_string()))
        .collect();
    v.sort();
    v.dedup();
    v
}

pub fn devanagari_digit(d: usize) -> char {
    char::from_u32(0x966 + d as u32).unwrap()
}

fn load_devanagari() -> Vec<Sample> {
    let mut v = Vec::new();
    for (group, path) in devanagari_fonts() {
        let Ok(font) = std::fs::read(&path).map_err(|_| ()).and_then(|b| FontVec::try_from_vec_and_index(b, 0).map_err(|_| ())) else { continue };
        if (0..10).any(|d| font.glyph_id(devanagari_digit(d)).0 == 0) {
            continue;
        }
        for d in 0..10 {
            if let Some(px) = data::render(&font, devanagari_digit(d)) {
                v.push(Sample { px, label: d, group: group.clone() });
            }
        }
    }
    v
}

/// espeak-ng voice `hi` with every speaker variant. Group = speaker.
fn load_hindi() -> Vec<Sample> {
    let bank = audio::mel_bank();
    let jobs: Vec<(usize, &str)> = (0..10).flat_map(|d| audio::SPEAKERS.iter().map(move |s| (d, *s))).collect();
    std::thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .chunks(jobs.len().div_ceil(16))
            .map(|part| {
                let bank = &bank;
                sc.spawn(move || {
                    part.iter()
                        .filter_map(|&(d, spk)| Some(Sample { px: audio::features(&audio::synth(&format!("hi+{spk}"), HINDI[d])?, bank)?, label: d, group: spk.to_string() }))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

pub fn load_forms() -> Vec<Form> {
    let digits = &data::grades()[1];
    let relabel = |v: Vec<Sample>| v.into_iter().map(|s| Sample { label: s.label - digits.first_label, ..s }).collect::<Vec<_>>();
    let raw = [
        (relabel(data::load(digits)), data::PIXELS),
        (load_devanagari(), data::PIXELS),
        (relabel(audio::load(digits)), audio::DIM),
        (load_hindi(), audio::DIM),
    ];
    raw.into_iter()
        .zip(FORMS)
        .map(|((samples, dim), name)| {
            let mut groups: Vec<String> = samples.iter().map(|s| s.group.clone()).collect();
            groups.sort();
            groups.dedup();
            Form { name, samples, groups, dim }
        })
        .collect()
}

/// The teacher: `n` pairs per pair type in `types`, each two training items of the same digit (shuffled: any digit).
/// Returns (form a, item index in a, form b, item index in b). `by[f][d]` = training item indices of form f, digit d.
pub fn curriculum(types: &[(usize, usize)], by: &[Vec<Vec<usize>>], n: usize, shuffled: bool, rng: &mut Rng) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::with_capacity(types.len() * n);
    for &(fa, fb) in types {
        assert!(!NEVER.contains(&norm(fa, fb)), "never-shown pair type {:?} presented", (FORMS[fa], FORMS[fb]));
        for _ in 0..n {
            let d = rng.below(10);
            let e = if shuffled { rng.below(10) } else { d };
            let (ia, ib) = (&by[fa][d], &by[fb][e]);
            out.push((fa, ia[rng.below(ia.len())], fb, ib[rng.below(ib.len())]));
        }
    }
    out
}

/// Concept hub built from co-occurring node pairs.
pub struct Hub {
    pmi: HashMap<(Node, Node), f32>, // both orders
    concept: HashMap<Node, usize>,   // component id, for linked nodes only
}

impl Hub {
    pub fn build(pairs: &[(Node, Node)]) -> Hub {
        // Per pair type: joint counts and marginals.
        let mut joint: BTreeMap<(Node, Node), f32> = BTreeMap::new();
        let mut marg: HashMap<((usize, usize), Node), f32> = HashMap::new();
        let mut total: HashMap<(usize, usize), f32> = HashMap::new();
        for &(a, b) in pairs {
            let (a, b) = if a.0 <= b.0 { (a, b) } else { (b, a) };
            let t = (a.0, b.0);
            *joint.entry((a, b)).or_default() += 1.0;
            *marg.entry((t, a)).or_default() += 1.0;
            *marg.entry((t, b)).or_default() += 1.0;
            *total.entry(t).or_default() += 1.0;
        }
        let mut pmi = HashMap::new();
        for (&(a, b), &c) in &joint {
            let t = (a.0, b.0);
            let p = (c * total[&t] / (marg[&(t, a)] * marg[&(t, b)])).log2();
            pmi.insert((a, b), p);
            pmi.insert((b, a), p);
        }
        // Link mutual-best partners (by count) that pass the count and PMI gates.
        let best = |x: Node, other: usize| {
            joint.iter().filter_map(|(&(a, b), &c)| if a == x && b.0 == other { Some((b, c)) } else if b == x && a.0 == other { Some((a, c)) } else { None }).max_by(|p, q| p.1.total_cmp(&q.1)).map(|p| p.0)
        };
        let mut parent: HashMap<Node, Node> = HashMap::new();
        fn find(p: &mut HashMap<Node, Node>, x: Node) -> Node {
            let r = *p.entry(x).or_insert(x);
            if r == x { x } else { let root = find(p, r); p.insert(x, root); root }
        }
        for (&(a, b), &c) in &joint {
            if c >= MIN_COUNT && pmi[&(a, b)] >= MIN_PMI && best(a, b.0) == Some(b) && best(b, a.0) == Some(a) {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent.insert(ra, rb);
            }
        }
        let nodes: Vec<Node> = parent.keys().copied().collect();
        let mut ids: BTreeMap<Node, usize> = BTreeMap::new();
        let mut concept = HashMap::new();
        for x in nodes {
            let r = find(&mut parent, x);
            let n = ids.len();
            concept.insert(x, *ids.entry(r).or_insert(n));
        }
        Hub { pmi, concept }
    }

    pub fn same_concept(&self, a: Node, b: Node) -> bool {
        matches!((self.concept.get(&a), self.concept.get(&b)), (Some(x), Some(y)) if x == y)
    }

    pub fn direct(&self, a: Node, b: Node) -> f32 {
        self.pmi.get(&(a, b)).copied().unwrap_or(f32::NEG_INFINITY)
    }

    /// Components that span at least two forms.
    pub fn concepts(&self) -> usize {
        let mut forms: HashMap<usize, Vec<usize>> = HashMap::new();
        for (n, c) in &self.concept {
            forms.entry(*c).or_default().push(n.0);
        }
        forms.values().filter(|f| f.len() >= 2).count()
    }
}

/// For each eval item of form a: candidates = one random eval item of form b per digit; pick the best `score`,
/// ties broken at random. Returns accuracy in %.
fn matching(fa: &[usize], fb_by: &[Vec<usize>], label_a: &[usize], score: impl Fn(usize, usize) -> f32, rng: &mut Rng) -> f32 {
    let mut hit = 0;
    for &q in fa {
        let pick = (0..10)
            .filter(|&d| !fb_by[d].is_empty())
            .map(|d| (d, fb_by[d][rng.below(fb_by[d].len())]))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(d, c)| (d, score(q, c), rng.uniform()))
            .max_by(|x, y| x.1.total_cmp(&y.1).then(x.2.total_cmp(&y.2)))
            .map(|x| x.0);
        hit += (pick == Some(label_a[q])) as usize;
    }
    hit as f32 / fa.len().max(1) as f32 * 100.0
}

fn run(forms: &[Form], eval: Split, seed: u64) -> Vec<(String, f32)> {
    let mut rng = Rng::new(seed * 7919 + 1);
    let mut out = Vec::new();
    let mut ids: Vec<Vec<Option<usize>>> = Vec::new(); // learner's category ID for every item
    let mut train_by: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut eval_by: Vec<Vec<Vec<usize>>> = Vec::new();
    for (fi, f) in forms.iter().enumerate() {
        let split = |s: &Sample| data::split_of(&f.groups, &s.group);
        let mut perm: Vec<usize> = (0..10).collect();
        for i in (1..10).rev() {
            perm.swap(i, rng.below(i + 1));
        }
        let (mut tb, mut eb) = (vec![Vec::new(); 10], vec![Vec::new(); 10]);
        for (i, s) in f.samples.iter().enumerate() {
            if trains_on(eval, split(s)) {
                tb[s.label].push(i);
            } else if split(s) == eval {
                eb[s.label].push(i);
            }
        }
        // Names: NAMES random training items per digit, told by form-local ID only.
        let mut named: Vec<usize> = Vec::new();
        for v in &tb {
            let mut v = v.clone();
            for i in (1..v.len()).rev() {
                v.swap(i, rng.below(i + 1));
            }
            named.extend(v.into_iter().take(names()));
        }
        for i in (1..named.len()).rev() {
            named.swap(i, rng.below(i + 1));
        }
        let mut m = Model::new(Config::default(), f.dim, seed * 10 + fi as u64 + 7);
        for &i in &named {
            m.learn(&f.samples[i].px, perm[f.samples[i].label]);
        }
        m.sleep();
        let id: Vec<Option<usize>> = par_map(&f.samples, |s| m.predict(&s.px));
        let ev: Vec<usize> = eb.iter().flatten().copied().collect();
        let acc = ev.iter().filter(|&&i| id[i] == Some(perm[f.samples[i].label])).count() as f32 / ev.len().max(1) as f32 * 100.0;
        out.push((format!("within-form {} ({} named, {} kf)", f.name, named.len(), m.keyframes()), acc));
        ids.push(id);
        train_by.push(tb);
        eval_by.push(eb);
    }
    let node = |f: usize, i: usize| ids[f][i].map(|c| (f, c));
    let hub_of = |pairs: &[(usize, usize, usize, usize)]| {
        let np: Vec<(Node, Node)> = pairs.iter().filter_map(|&(fa, ia, fb, ib)| Some((node(fa, ia)?, node(fb, ib)?))).collect();
        Hub::build(&np)
    };
    let pairs = curriculum(&SHOWN, &train_by, PAIRS_PER_TYPE, false, &mut rng);
    assert!(pairs.iter().all(|&(a, _, b, _)| SHOWN.contains(&norm(a, b))));
    let hub = hub_of(&pairs);
    let shuf = hub_of(&curriculum(&SHOWN, &train_by, PAIRS_PER_TYPE, true, &mut rng));
    out.push(("concepts found (hub, spanning 2+ forms)".into(), hub.concepts() as f32));

    let mut means: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (kind, types) in [("shown", &SHOWN[..]), ("never-shown", &NEVER[..])] {
        for &(a, b) in types {
            for (fa, fb) in [(a, b), (b, a)] {
                let qa: Vec<usize> = eval_by[fa].iter().flatten().copied().collect();
                let la: Vec<usize> = forms[fa].samples.iter().map(|s| s.label).collect();
                let same = |h: &Hub, q: usize, c: usize| matches!((node(fa, q), node(fb, c)), (Some(x), Some(y)) if h.same_concept(x, y)) as u8 as f32;
                let dir = |q: usize, c: usize| match (node(fa, q), node(fb, c)) {
                    (Some(x), Some(y)) => hub.direct(x, y),
                    _ => f32::NEG_INFINITY,
                };
                let r = [
                    ("hub", matching(&qa, &eval_by[fb], &la, |q, c| same(&hub, q, c), &mut rng)),
                    ("direct only", matching(&qa, &eval_by[fb], &la, dir, &mut rng)),
                    ("hub, shuffled pairs", matching(&qa, &eval_by[fb], &la, |q, c| same(&shuf, q, c), &mut rng)),
                ];
                for (method, v) in r {
                    out.push((format!("{kind} {}->{} {method}", forms[fa].name, forms[fb].name), v));
                    means.entry(format!("{kind} MEAN {method}")).or_default().push(v);
                }
            }
        }
    }
    for (k, v) in means {
        out.push((k, v.iter().sum::<f32>() / v.len() as f32));
    }
    out
}

fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let chunk = items.len().div_ceil(threads).max(1);
    let f = &f;
    std::thread::scope(|sc| {
        let hs: Vec<_> = items.chunks(chunk).map(|part| sc.spawn(move || part.iter().map(f).collect::<Vec<R>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// `concept [val|N]`: val = 2 seeds on the val split (train on train); N = exam, N seeds (train on train+val).
pub fn main(args: &[String]) {
    let t = Instant::now();
    let (eval, seeds) = match args.first().map(String::as_str) {
        Some("val") => (Split::Val, 2),
        Some(n) => (Split::Exam, n.parse().expect("concept mode takes 'val' or a seed count")),
        None => (Split::Exam, 1),
    };
    let forms = load_forms();
    for f in &forms {
        let count = |sp| f.groups.iter().filter(|g| data::split_of(&f.groups, g) == sp).count();
        let items = |sp| f.samples.iter().filter(|s| data::split_of(&f.groups, &s.group) == sp).count();
        println!(
            "{:<10} {} groups = {} train / {} val / {} exam | items {} / {} / {}",
            f.name, f.groups.len(), count(Split::Train), count(Split::Val), count(Split::Exam), items(Split::Train), items(Split::Val), items(Split::Exam)
        );
    }
    println!("devanagari fonts: {} files; groups (styles) {:?}", devanagari_fonts().len(), forms[DEV].groups);
    println!("data ready in {:.1}s | {eval:?}, {seeds} seed(s), names {}, pairs/type {PAIRS_PER_TYPE}, min count {MIN_COUNT}, min PMI {MIN_PMI}\n", t.elapsed().as_secs_f32(), names());
    let runs: Vec<Vec<(String, f32)>> = (0..seeds).map(|s| run(&forms, eval, s)).collect();
    println!("{:<62} {:>7} {:>7} {:>7}", format!("metric ({eval:?}, %)"), "mean", "min", "max");
    for (i, (name, _)) in runs[0].iter().enumerate() {
        let v: Vec<f32> = runs.iter().map(|r| r[i].1).collect();
        let (lo, hi) = (v.iter().cloned().fold(f32::MAX, f32::min), v.iter().cloned().fold(f32::MIN, f32::max));
        println!("{name:<62} {:>7.1} {lo:>7.1} {hi:>7.1}", v.iter().sum::<f32>() / v.len() as f32);
    }
    let get = |k: &str| runs.iter().map(|r| r.iter().find(|x| x.0 == k).unwrap().1).sum::<f32>() / runs.len() as f32;
    let (h, d) = (get("never-shown MEAN hub"), get("never-shown MEAN direct only"));
    println!("\nwin check ({eval:?}): never-shown hub {h:.1} >= 40.0 and > direct {d:.1}: {}", if h >= 40.0 && h > d { "PASS" } else { "FAIL" });
    println!("done in {:.1}s", t.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hub_links_transitively() {
        // Digits 0..3; form-local IDs differ per form. Only shown types co-occur.
        let id = |f: usize, d: usize| (f, (d * (f + 1) + f) % 10);
        let mut pairs = Vec::new();
        for _ in 0..10 {
            for d in 0..4 {
                for &(a, b) in &SHOWN {
                    pairs.push((id(a, d), id(b, d)));
                }
            }
        }
        pairs.push((id(LAT, 0), id(ENG, 1))); // a little noise below the count gate
        let h = Hub::build(&pairs);
        for d in 0..4 {
            for &(a, b) in &NEVER {
                assert!(h.same_concept(id(a, d), id(b, d)), "digit {d}: {a}-{b} linked through the hub");
                assert_eq!(h.direct(id(a, d), id(b, d)), f32::NEG_INFINITY, "never co-occurred directly");
            }
            for e in 0..4 {
                assert_eq!(h.same_concept(id(DEV, d), id(ENG, e)), d == e);
            }
        }
        assert_eq!(h.concepts(), 4);
    }

    #[test]
    fn curriculum_never_presents_never_shown_types() {
        let by: Vec<Vec<Vec<usize>>> = (0..4).map(|f| (0..10).map(|d| vec![f * 100 + d]).collect()).collect();
        let p = curriculum(&SHOWN, &by, 50, false, &mut Rng::new(1));
        assert_eq!(p.len(), 200);
        assert!(p.iter().all(|&(a, _, b, _)| SHOWN.contains(&norm(a, b)) && !NEVER.contains(&norm(a, b))));
        assert!(p.iter().all(|&(_, ia, _, ib)| ia % 100 == ib % 100), "same digit in every pair");
    }

    #[test]
    #[should_panic(expected = "never-shown")]
    fn curriculum_rejects_never_shown_type() {
        let by: Vec<Vec<Vec<usize>>> = (0..4).map(|_| (0..10).map(|d| vec![d]).collect()).collect();
        curriculum(&[(HIN, LAT)], &by, 1, false, &mut Rng::new(1));
    }

    #[test]
    fn devanagari_digits_render_non_empty() {
        let fonts = devanagari_fonts();
        assert!(!fonts.is_empty(), "no Devanagari fonts on the system");
        let font = FontVec::try_from_vec_and_index(std::fs::read(&fonts[0].1).unwrap(), 0).unwrap();
        for d in 0..10 {
            let px = data::render(&font, devanagari_digit(d)).expect("glyph renders");
            assert!(px.iter().sum::<f32>() > 5.0, "digit {d} has ink");
        }
        let (a, b) = (data::render(&font, devanagari_digit(1)).unwrap(), data::render(&font, devanagari_digit(7)).unwrap());
        assert!(a != b, "different digits, different glyphs");
    }
}
