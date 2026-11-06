//! L7: a real teacher's language. L6 grounded four scripted words ("me", "box", "bug", "rock"), one per utterance.
//! Here the teacher is Claude Haiku (medium effort, run from Claude Code): it wrote free, child-directed English
//! once, before any run, from a short brief that says only what each kind of thing is like (`agent/teacher/`):
//! `narration.json`, 60 utterances per kind (me / box / bug / rock), and, from a SEPARATE call, `instructions.json`,
//! 40 instructions per goal type ("me": go to the mark; "box": push the box onto it). Its wording is its own:
//! synonyms, function words, praise, questions. The learner hears TEXT tokens (lowercase letter runs), not audio:
//! this stage tests grounding under natural language, not speech recognition (L6 covers that).
//!
//! Life per seed: L6's (`l6::seed_run`): L1 training, 25 L4 worlds with the teacher talking, then WORLDS goal worlds.
//! - Teachers (paired: same moments, P_SAY as L6): at a speaking moment the referent is L6's (`l6::referent`).
//!   Haiku teacher: a uniformly drawn narration line for the referent's kind (the line is not conditioned on what
//!   happened, only on the kind). Scripted teacher: the one word WORDS[kind] (L6 eps 0, text instead of audio).
//! - Grounding (learner): counts n(token, attended category), each distinct token once per utterance; meaning of a
//!   token = L6's Laplace-PMI argmax (`l6::pmi_bind`), strength = that PMI in bits.
//! - Instruction parsing (learner): among the instruction's tokens heard at least MIN_TOK times, the one with the
//!   strongest binding gives the category. No known token: unbound (the goal fails).
//! - Arms, all with L6b's picking (`l6b::run`): Haiku language; scripted word; kind given directly (exhaustive
//!   noise-free binding, upper bound); random kind. The instruction line is drawn uniformly per goal.
//!
//! Pre-registered (written before any run; dev = seeds 1-3, iteration allowed there): verdict sets 73-75 and 76-78,
//! run once. Win: on both sets, Haiku-language success >= scripted-word success - 5 points, AND McNemar exact
//! (Haiku vs random kind) has Haiku-only > random-only with p < 0.05.
//! Result: fails (README). Box instructions match the scripted word; "me" instructions mostly fail: Haiku's
//! imperatives ("walk to the spot", "get yourself onto the mark") use words its narration never paired with the self.
//!
//! L7b (`l7 v2`): the syllabus loop. Opus read that failure and revised the brief for the "me" lessons only (talk
//! about the learner going, getting somewhere, standing, itself); a new Haiku call wrote `narration_me_v2.json`
//! without seeing the instruction pool. Box/bug/rock lessons and the instructions are unchanged. Teachers v1 and v2
//! are paired (same moments, same line indices, same goals). Pre-registered (written before v2 lessons existed;
//! dev = 1-3): verdict sets 79-81 and 82-84, run once. Win: on both sets, v2's "me"-goal success >= v1's + 20
//! points, AND McNemar exact on "me" goals has v2-only > v1-only with p < 0.05. The L7 bar is reported too.

use crate::l1::{self, Mode, NP};
use crate::l3b::Kinds;
use crate::l3c::{self, Hook, M};
use crate::l4::Ctx;
use crate::l5::Mind;
use crate::l5fair::{fair_goal, mcnemar, pct};
use crate::l6::{NC, WORDS, attend, me_goal, pmi_bind, referent};
use crate::pixel::World;
use crate::stats;
use keyframe::model::Rng;
use std::collections::HashMap;

const P_SAY: f32 = 0.1; // as L6
const MIN_TOK: usize = 5;
const WORLDS: u64 = 200; // as L6
const KINDS: [&str; 4] = ["me", "box", "bug", "rock"]; // JSON keys, index = true type
const ARMS: [&str; 4] = ["Haiku language", "scripted word", "kind given directly", "random kind"];

pub fn tokens(s: &str) -> Vec<String> {
    let mut v: Vec<String> = s.to_lowercase().split(|c: char| !c.is_ascii_lowercase()).filter(|t| !t.is_empty()).map(String::from).collect();
    v.sort();
    v.dedup();
    v
}

fn pool(file: &str, keys: &[&str]) -> Vec<Vec<String>> {
    let path = format!("{}/teacher/{file}", env!("CARGO_MANIFEST_DIR"));
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))).expect("teacher JSON");
    keys.iter().map(|k| j[k].as_array().unwrap_or_else(|| panic!("{path}: no {k}")).iter().map(|s| s.as_str().unwrap().to_string()).collect()).collect()
}

/// Token -> (category, PMI in bits) for tokens heard >= MIN_TOK times. Same smoothing as `pmi_bind`.
pub fn strengths(n: &[[usize; NC]]) -> Vec<Option<(usize, f64)>> {
    let nw = n.len() as f64;
    let total = n.iter().flatten().sum::<usize>() as f64 + nw * NC as f64;
    let nc: Vec<f64> = (0..NC).map(|c| n.iter().map(|r| r[c]).sum::<usize>() as f64).collect();
    let bind = pmi_bind(n);
    n.iter()
        .zip(bind)
        .map(|(r, b)| {
            let rw = r.iter().sum::<usize>() as f64;
            b.filter(|_| rw as usize >= MIN_TOK).map(|c| (c, ((r[c] as f64 + 1.0) * total / ((rw + NC as f64) * (nc[c] + nw))).log2()))
        })
        .collect()
}

/// The category an instruction names: its strongest known token's binding.
pub fn parse(instr: &str, vocab: &HashMap<String, usize>, st: &[Option<(usize, f64)>]) -> Option<(usize, String)> {
    tokens(instr).into_iter().filter_map(|t| vocab.get(&t).and_then(|&i| st[i]).map(|(c, s)| (c, s, t))).max_by(|a, b| a.1.total_cmp(&b.1)).map(|(c, _, t)| (c, t))
}

struct SeedOut {
    rows: Vec<(usize, [bool; 4], bool)>, // (goal type, success per arm, Haiku parse named the right kind)
    top: Vec<String>,                     // strongest tokens per category, with the category's majority type
    utter: usize,
}

fn seed_run(seed: u64, narr: &[Vec<String>], instr: &[Vec<String>]) -> SeedOut {
    let (mut cont, _) = l1::train(seed, Mode::Cells);
    let mut r = Rng::new(seed ^ 0x0013_A3F0); // as L6: same actions and worlds
    let (mut km, mut m, mut cx) = (Kinds::default(), M::default(), Ctx { contextual: true, ..Default::default() });
    let mut events: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    for ep in 0..25u64 {
        let mut hook = |h: &Hook| events.push((referent(h), attend(h)));
        l3c::episode_hook(&mut World::new(2_000_000 + seed * 1000 + ep), 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx), Some(&mut hook));
    }
    // teachers (paired draws)
    let mut tr = Rng::new(seed ^ 0x7EAC_4E57);
    let (mut vocab, mut hn, mut sn, mut utter) = (HashMap::<String, usize>::new(), Vec::<[usize; NC]>::new(), vec![[0usize; NC]; 4], 0);
    for &(truth, cat) in &events {
        let Some(t) = truth else { continue };
        let (u, line) = (tr.uniform(), tr.below(narr[t].len()));
        if u >= P_SAY {
            continue;
        }
        utter += 1;
        let Some(c) = cat else { continue };
        sn[t][c] += 1;
        for tok in tokens(&narr[t][line]) {
            let i = *vocab.entry(tok).or_insert_with(|| { hn.push([0; NC]); hn.len() - 1 });
            hn[i][c] += 1;
        }
    }
    let hs = strengths(&hn);
    let sb = pmi_bind(&sn);
    // scoring: majority referent per category; the exhaustive noise-free binding
    let mut tab = vec![[0usize; NC]; 5];
    events.iter().for_each(|&(t, c)| if let Some(c) = c { tab[t.unwrap_or(4)][c] += 1 });
    let major: Vec<usize> = (0..NC).map(|c| (0..5).max_by_key(|&t| (tab[t][c], std::cmp::Reverse(t))).unwrap()).collect();
    let given = pmi_bind(&tab[..4]);
    let present: Vec<usize> = (0..NC).filter(|&c| (0..5).any(|t| tab[t][c] > 0)).collect();
    let typ_name = ["me", "box", "bug", "rock", "none"];
    let mut top = Vec::new();
    for c in 0..NC {
        let mut v: Vec<(&String, f64)> = vocab.iter().filter_map(|(t, &i)| hs[i].filter(|b| b.0 == c).map(|b| (t, b.1))).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        if !v.is_empty() {
            top.push(format!("cat{c}({}): {}", typ_name[major[c]], v.iter().take(5).map(|(t, s)| format!("{t} {s:.1}")).collect::<Vec<_>>().join(", ")));
        }
    }

    let mut gr = Rng::new(seed ^ 0x0006_60A1); // goals and random kinds (ground truth / no arm)
    let mut ir = Rng::new(seed ^ 0x1257_0C7D); // instruction lines
    let mut rows = Vec::new();
    for ep in 0..WORLDS {
        let ws = 3_000_000 + seed * 1000 + ep;
        let mut w = World::new(ws);
        let (mut trk, trace, prev, acts) = l3c::episode_in(&mut w, 2, &mut cont, &mut r, &mut km, &mut m, Some(&mut cx));
        let typ = gr.below(2);
        let Some((gx, gy)) = (if typ == 1 { fair_goal(&w, &mut gr).map(|x| x.1) } else { me_goal(&w, &mut gr) }) else { continue };
        let line = &instr[typ][ir.below(instr[typ].len())];
        let rand = present[gr.below(present.len())];
        trk.aim = None;
        let base = Mind { prev, trace, tr: trk, cont: cont.clone(), km: km.clone(), cx: cx.clone(), look: Default::default() };
        let h = parse(line, &vocab, &hs).map(|x| x.0);
        let cats = [h, sb[typ], given[typ], Some(rand)];
        let arm_seed = seed * 7_777 + ep * 31 + 5;
        let ok = std::array::from_fn(|i| crate::l6b::run(cats[i], typ, gy * NP + gx, ws, &acts, &base, arm_seed).0);
        rows.push((typ, ok, h.is_some_and(|c| major[c] == typ)));
    }
    SeedOut { rows, top, utter }
}

/// Prints one set; returns (Haiku %, scripted %, McNemar b, c, p Haiku vs random).
fn table(seeds: &[u64], rs: &[SeedOut]) -> (f32, f32, usize, usize, f64) {
    let rows: Vec<&(usize, [bool; 4], bool)> = rs.iter().flat_map(|s| s.rows.iter()).collect();
    let n = rows.len();
    println!("\nseeds {seeds:?}: {n} goals ({} box, {} me)", rows.iter().filter(|r| r.0 == 1).count(), rows.iter().filter(|r| r.0 == 0).count());
    for (s, o) in seeds.iter().zip(rs) {
        println!("seed {s}: {} utterances; strongest tokens per category: {}", o.utter, o.top.join(" | "));
    }
    let parsed = |t: usize| (rows.iter().filter(|r| r.0 == t && r.2).count(), rows.iter().filter(|r| r.0 == t).count());
    let ((pb, nb), (pm, nm)) = (parsed(1), parsed(0));
    println!("Haiku instruction parsed to the right kind: box {pb}/{nb} = {:.1}%, me {pm}/{nm} = {:.1}%", pct(pb, nb), pct(pm, nm));
    println!("| arm | success (pooled) | box goals | me goals | per seed, mean [min,max] |\n|---|---|---|---|---|");
    let succ = |i: usize, typ: Option<usize>| {
        let v: Vec<_> = rows.iter().filter(|r| typ.is_none_or(|t| r.0 == t)).collect();
        (v.iter().filter(|r| r.1[i]).count(), v.len())
    };
    for (i, name) in ARMS.iter().enumerate() {
        let ((s, n), (sb, nb), (sm, nm)) = (succ(i, None), succ(i, Some(1)), succ(i, Some(0)));
        let per = stats(&rs.iter().map(|o| pct(o.rows.iter().filter(|r| r.1[i]).count(), o.rows.len())).collect::<Vec<_>>());
        println!("| {name} | {s}/{n} = {:.1}% | {sb}/{nb} = {:.1}% | {sm}/{nm} = {:.1}% | {per} |", pct(s, n), pct(sb, nb), pct(sm, nm));
    }
    let disc = |x: usize, y: usize| (rows.iter().filter(|r| r.1[x] && !r.1[y]).count(), rows.iter().filter(|r| !r.1[x] && r.1[y]).count());
    let ((b, c), (b2, c2)) = (disc(0, 3), disc(0, 1));
    println!("McNemar Haiku vs random kind b = {b}, c = {c}, p = {:.4}; Haiku vs scripted b = {b2}, c = {c2}, p = {:.4}", mcnemar(b, c), mcnemar(b2, c2));
    (pct(succ(0, None).0, n), pct(succ(1, None).0, n), b, c, mcnemar(b, c))
}

/// `new`: the verdict sets 73-75 and 76-78 (v2: 79-81 and 82-84), run once. Otherwise the dev set 1-3.
pub fn main(new: bool, v2: bool) {
    if v2 {
        return main_v2(new);
    }
    let start = std::time::Instant::now();
    let (narr, instr) = (pool("narration.json", &KINDS), pool("instructions.json", &KINDS[..2]));
    println!("L7, cells: a real teacher's language (Claude Haiku). {} narration lines, {} instruction lines; P_SAY {P_SAY}, MIN_TOK {MIN_TOK}; scripted words {WORDS:?}.", narr.iter().map(|v| v.len()).sum::<usize>(), instr.iter().map(|v| v.len()).sum::<usize>());
    let sets: Vec<Vec<u64>> = if new { vec![vec![73, 74, 75], vec![76, 77, 78]] } else { vec![vec![1, 2, 3]] };
    let mut verdict = Vec::new();
    for s in &sets {
        let rs: Vec<SeedOut> = std::thread::scope(|sc| s.iter().map(|&x| { let (a, b) = (&narr, &instr); sc.spawn(move || seed_run(x, a, b)) }).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        verdict.push(table(s, &rs));
    }
    if new {
        // Pre-registered (module doc).
        let ok = verdict.iter().all(|&(h, s, b, c, p)| h >= s - 5.0 && b > c && p < 0.05);
        let txt: Vec<String> = verdict.iter().map(|(h, s, b, c, p)| format!("Haiku {h:.1}% vs scripted {s:.1}% (vs random b {b}, c {c}, p {p:.4})")).collect();
        println!("\nverdict: {}; L7 WINS: {ok}", txt.join("; "));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

fn main_v2(new: bool) {
    let start = std::time::Instant::now();
    let (v1, instr) = (pool("narration.json", &KINDS), pool("instructions.json", &KINDS[..2]));
    let mut v2 = v1.clone();
    v2[0] = pool("narration_me_v2.json", &KINDS[..1]).remove(0);
    assert_eq!(v1[0].len(), v2[0].len(), "paired line draws need equal pool sizes");
    println!("L7b, cells: the syllabus loop. Teacher v1 vs v2 (revised \"me\" lessons); paired.");
    let sets: Vec<Vec<u64>> = if new { vec![vec![79, 80, 81], vec![82, 83, 84]] } else { vec![vec![1, 2, 3]] };
    let mut verdict = Vec::new();
    for s in &sets {
        let go = |narr: &Vec<Vec<String>>| -> Vec<SeedOut> { std::thread::scope(|sc| s.iter().map(|&x| { let (a, b) = (narr, &instr); sc.spawn(move || seed_run(x, a, b)) }).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect()) };
        let (r1, r2) = (go(&v1), go(&v2));
        println!("\n== teacher v1 ==");
        let l7a = table(s, &r1);
        println!("\n== teacher v2 ==");
        let l7b = table(s, &r2);
        let me: Vec<(bool, bool)> = r1.iter().zip(&r2).flat_map(|(a, b)| a.rows.iter().zip(&b.rows).inspect(|(x, y)| assert_eq!(x.0, y.0, "goals must be paired")).filter(|(x, _)| x.0 == 0).map(|(x, y)| (x.1[0], y.1[0]))).collect();
        let (s1, s2) = (me.iter().filter(|p| p.0).count(), me.iter().filter(|p| p.1).count());
        let (b, c) = (me.iter().filter(|p| p.1 && !p.0).count(), me.iter().filter(|p| p.0 && !p.1).count());
        let (p1, p2) = (pct(s1, me.len()), pct(s2, me.len()));
        println!("\n\"me\" goals, Haiku language: v1 {s1}/{} = {p1:.1}%, v2 {s2}/{} = {p2:.1}%; McNemar v2-only b = {b}, v1-only c = {c}, p = {:.4}", me.len(), me.len(), mcnemar(b, c));
        verdict.push((p1, p2, b, c, mcnemar(b, c), l7a, l7b));
    }
    if new {
        // Pre-registered (module doc).
        let ok = verdict.iter().all(|v| v.1 >= v.0 + 20.0 && v.2 > v.3 && v.4 < 0.05);
        let bar = verdict.iter().all(|v| v.6.0 >= v.6.1 - 5.0 && v.6.2 > v.6.3 && v.6.4 < 0.05);
        let txt: Vec<String> = verdict.iter().map(|v| format!("me v1 {:.1}% -> v2 {:.1}% (b {}, c {}, p {:.4}); overall v2 {:.1}% vs scripted {:.1}%", v.0, v.1, v.2, v.3, v.4, v.6.0, v.6.1)).collect();
        println!("\nverdict: {}; L7b WINS: {ok}; L7 bar met by v2: {bar}", txt.join("; "));
    }
    println!("total time {:.1}s", start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_lowercase_letter_runs_once_each() {
        assert_eq!(tokens("Push the box, the BOX!"), vec!["box", "push", "the"]);
        assert_eq!(tokens("bump it 'til it's on"), vec!["bump", "it", "on", "s", "til"]);
    }

    #[test]
    fn strengths_agree_with_pmi_bind_and_parse_takes_the_strongest_token() {
        let mut n = vec![[0usize; NC]; 3]; // tokens: box (cat 4), the (spread), rare (1 count)
        n[0][4] = 30;
        n[0][0] = 1;
        n[1] = [5; NC];
        n[2][7] = 1;
        let st = strengths(&n);
        let b = pmi_bind(&n);
        assert_eq!(st[0].map(|x| x.0), b[0]);
        assert_eq!(st[2], None, "rare tokens are not used");
        let vocab: HashMap<String, usize> = [("box", 0), ("the", 1), ("rare", 2)].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        assert_eq!(parse("push the box", &vocab, &st), Some((4, "box".into())));
        assert_eq!(parse("rare spot", &vocab, &st), None);
    }

    #[test]
    fn teacher_pools_load_with_every_kind() {
        let (narr, instr) = (pool("narration.json", &KINDS), pool("instructions.json", &KINDS[..2]));
        assert!(narr.iter().all(|v| v.len() >= 40) && instr.iter().all(|v| v.len() >= 20));
        // the held-out instructions come from a separate call; report (not assert) overlap with narration
        let nt: std::collections::HashSet<String> = narr.iter().flatten().flat_map(|s| tokens(s)).collect();
        let it: Vec<String> = instr.iter().flatten().flat_map(|s| tokens(s)).collect();
        println!("instruction tokens also in narration: {}/{}", it.iter().filter(|t| nt.contains(*t)).count(), it.len());
    }
}
