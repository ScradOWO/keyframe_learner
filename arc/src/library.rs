//! Sleep for programs: library learning by compression, in the spirit of
//! DreamCoder's abstraction step.
//!
//! A library entry is a chain of 2-3 slots. A slot is a concrete op (possibly an
//! earlier library op) or a free family (its variant is paid at each use).
//! Description length is a two-part code under a uniform code over the
//! vocabulary (families, END, library entries): DL = sum of entry bodies plus
//! sum of programs rewritten optimally with the library. An entry is added only
//! if DL falls (the MDL gate). The learned prior is refit on rewritten programs.
//!
//! shortcut: the gate uses a uniform token code, not the fitted bigram prior;
//! upgrade to a prequential bigram code if entries look prior-redundant.

use crate::dsl::{all_ops, describe_op, Op, Program, NF};
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq)]
pub enum Slot {
    Op(Op),
    /// Any variant of this (base) family.
    Free(usize),
}

#[derive(Clone, Debug, Default)]
pub struct Library {
    pub entries: Vec<Vec<Slot>>,
}

/// Learned finishers have task-specific tables; they never enter a library.
fn finisher(o: &Op) -> bool {
    matches!(o, Op::Recolor(..) | Op::Local(_) | Op::Stamp(_))
}

/// Expand library ops into base ops.
pub fn flatten(ops: &[Op]) -> Vec<Op> {
    ops.iter()
        .flat_map(|o| match o {
            Op::Lib { body, .. } => flatten(body),
            _ => vec![o.clone()],
        })
        .collect()
}

pub fn flatten_prog(p: &Program) -> Program {
    Program { ops: flatten(&p.ops), cmap: p.cmap }
}

impl Library {
    /// Bits per token: uniform over families, END and entries.
    pub fn token_bits(&self) -> f64 {
        ((NF + 1 + self.entries.len()) as f64).log2()
    }

    /// Concrete op instances of entry j, one per variant of its free slot.
    pub fn instances(&self, j: usize) -> Vec<Op> {
        let slots = &self.entries[j];
        let fills: Vec<Option<Op>> = match slots.iter().find_map(|s| if let Slot::Free(f) = s { Some(*f) } else { None }) {
            None => vec![None],
            Some(f) => all_ops().into_iter().filter(|o| o.family() == f).map(Some).collect(),
        };
        let n = fills.len();
        fills
            .into_iter()
            .enumerate()
            .map(|(v, x)| {
                let body: Vec<Op> = slots.iter().map(|s| if let Slot::Op(o) = s { o.clone() } else { x.clone().unwrap() }).collect();
                Op::Lib { id: j as u16, var: v as u16, nvar: n as u16, body: body.into() }
            })
            .collect()
    }

    pub fn all_instances(&self) -> Vec<Op> {
        (0..self.entries.len()).flat_map(|j| self.instances(j)).collect()
    }

    /// Variants per entry, for `Prior::fit_lib`.
    pub fn vars(&self) -> Vec<usize> {
        (0..self.entries.len()).map(|j| self.instances(j).len()).collect()
    }

    /// Bits of entry j's body: its slot tokens, END, and concrete parameters.
    pub fn entry_bits(&self, j: usize) -> f64 {
        let s = &self.entries[j];
        (s.len() + 1) as f64 * self.token_bits() + s.iter().map(|x| if let Slot::Op(o) = x { o.param_bits() } else { 0.0 }).sum::<f64>()
    }

    /// Bits of a program (already in library form). With no library this is `Program::bits`.
    pub fn program_bits(&self, p: &Program) -> f64 {
        (p.tokens().len() - 1) as f64 * self.token_bits() + p.param_bits()
    }

    /// Cheapest rewriting of `p` (any form) with library ops; output is unchanged
    /// because a library op runs its body.
    pub fn rewrite(&self, p: &Program) -> Program {
        let insts: Vec<(Vec<Op>, Op)> = self.all_instances().into_iter().map(|o| (flatten(std::slice::from_ref(&o)), o)).collect();
        self.rewrite_with(p, &insts)
    }

    fn rewrite_with(&self, p: &Program, insts: &[(Vec<Op>, Op)]) -> Program {
        let f = flatten(&p.ops);
        let n = f.len();
        let tb = self.token_bits();
        // dp[i]: bits of f[i..]; choice[i]: the op covering f[i] and its length.
        let mut dp = vec![0.0; n + 1];
        let mut choice: Vec<(Op, usize)> = vec![(Op::Rot90, 1); n];
        for i in (0..n).rev() {
            dp[i] = tb + f[i].param_bits() + dp[i + 1];
            choice[i] = (f[i].clone(), 1);
            for (body, op) in insts {
                let k = body.len();
                if i + k <= n && f[i..i + k] == body[..] {
                    let c = tb + op.param_bits() + dp[i + k];
                    if c < dp[i] - 1e-9 {
                        dp[i] = c;
                        choice[i] = (op.clone(), k);
                    }
                }
            }
        }
        let mut ops = Vec::new();
        let mut i = 0;
        while i < n {
            ops.push(choice[i].0.clone());
            i += choice[i].1;
        }
        Program { ops, cmap: p.cmap }
    }

    /// Two-part description length of `progs` under this library.
    pub fn total_dl(&self, progs: &[Program]) -> f64 {
        let insts: Vec<(Vec<Op>, Op)> = self.all_instances().into_iter().map(|o| (flatten(std::slice::from_ref(&o)), o)).collect();
        let lib: f64 = (0..self.entries.len()).map(|j| self.entry_bits(j)).sum();
        lib + progs.iter().map(|p| self.program_bits(&self.rewrite_with(p, &insts))).sum::<f64>()
    }

    pub fn describe(&self, j: usize) -> String {
        let s: Vec<String> = self.entries[j]
            .iter()
            .map(|x| match x {
                Slot::Op(o) => describe_op(o),
                Slot::Free(f) => format!("{}(*)", crate::dsl::FAMILIES[*f]),
            })
            .collect();
        format!("L{j} = {}", s.join(" > "))
    }
}

/// Does `slots` match `ops` at position i?
fn matches_at(slots: &[Slot], ops: &[Op], i: usize) -> bool {
    i + slots.len() <= ops.len()
        && slots.iter().zip(&ops[i..]).all(|(s, o)| match s {
            Slot::Op(x) => x == o,
            Slot::Free(f) => o.family() == *f,
        })
}

/// One sleep round: greedily add the entry that most reduces total DL, while
/// some entry reduces it, up to `max_new`. Returns the new library and, per
/// added entry, (DL before, DL after), plus the best rejected candidate and the
/// bits it would have added.
pub fn sleep(progs: &[Program], lib: &Library, max_new: usize) -> (Library, Vec<(f64, f64)>, Option<(String, f64)>) {
    let mut lib = lib.clone();
    let mut log = Vec::new();
    let mut rejected = None;
    for _ in 0..max_new {
        let base = lib.total_dl(progs);
        let cur: Vec<Vec<Op>> = progs.iter().map(|p| lib.rewrite(p).ops).collect();
        let mut seen = HashSet::new();
        let mut cands: Vec<Vec<Slot>> = Vec::new();
        for ops in &cur {
            for k in 2..=3 {
                for w in ops.windows(k).filter(|w| !w.iter().any(finisher)) {
                    let conc: Vec<Slot> = w.iter().cloned().map(Slot::Op).collect();
                    let mut v = vec![conc.clone()];
                    for (i, o) in w.iter().enumerate() {
                        if o.family() < NF && o.variant().1 > 1 {
                            let mut c = conc.clone();
                            c[i] = Slot::Free(o.family());
                            v.push(c);
                        }
                    }
                    for c in v {
                        if seen.insert(format!("{c:?}")) {
                            cands.push(c);
                        }
                    }
                }
            }
        }
        // An entry used by fewer than 2 programs cannot pay for its body.
        cands.retain(|c| cur.iter().filter(|ops| (0..ops.len()).any(|i| matches_at(c, ops, i))).count() >= 2);
        let best = cands
            .into_iter()
            .map(|c| {
                let mut l = lib.clone();
                l.entries.push(c);
                (l.total_dl(progs), l)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match best {
            Some((dl, l)) if dl < base - 1e-9 => {
                log.push((base, dl));
                lib = l;
            }
            Some((dl, l)) => {
                rejected = Some((l.describe(l.entries.len() - 1), dl - base));
                break;
            }
            None => break,
        }
    }
    (lib, log, rejected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{search_ops, Budget, Prior};
    use crate::Grid;
    use Op::*;

    fn prog(ops: Vec<Op>) -> Program {
        Program { ops, cmap: None }
    }

    #[test]
    fn finds_planted_composition() {
        let fillers = [Rot90, FlipH, Gravity(0), Transpose, Mirror(0), Period];
        let mut progs: Vec<Program> = fillers.iter().map(|f| prog(vec![f.clone(), CropBbox, Upscale(2)])).collect();
        progs.push(prog(vec![Rot180]));
        let (lib, log, _) = sleep(&progs, &Library::default(), 3);
        assert_eq!(lib.entries[0], vec![Slot::Op(CropBbox), Slot::Op(Upscale(2))]);
        assert!(log.iter().all(|(a, b)| b < a));
        // empty library: DL is the plain uniform MDL
        let plain: f64 = progs.iter().map(|p| p.bits()).sum();
        assert!((Library::default().total_dl(&progs) - plain).abs() < 1e-9);
    }

    #[test]
    fn mdl_gate_rejects_unpaid_abstraction() {
        // [Rot90, FlipH] in two programs: saving one token each does not pay for the body.
        let progs = vec![prog(vec![Rot90, FlipH]), prog(vec![Rot90, FlipH, Gravity(0)]), prog(vec![Transpose]), prog(vec![Period])];
        let mut l = Library::default();
        l.entries.push(vec![Slot::Op(Rot90), Slot::Op(FlipH)]);
        assert!(l.total_dl(&progs) > Library::default().total_dl(&progs));
        let (lib, log, rej) = sleep(&progs, &Library::default(), 3);
        assert!(lib.entries.is_empty() && log.is_empty());
        assert!(rej.unwrap().1 > 0.0);
    }

    #[test]
    fn rewrite_preserves_output() {
        let mut lib = Library::default();
        lib.entries.push(vec![Slot::Op(Upscale(2)), Slot::Free(3)]); // Upscale(2) > flip_h(*)
        lib.entries.push(vec![Slot::Op(Rot90), Slot::Op(lib.instances(0)[0].clone())]); // nested
        let p = prog(vec![Rot90, Upscale(2), FlipH, Transpose]);
        let r = lib.rewrite(&p);
        assert_eq!(r.ops.len(), 2);
        assert!(matches!(r.ops[0], Lib { id: 1, .. }));
        let x = Grid::from_rows(&[&[1, 2, 0], &[0, 3, 4]]);
        assert_eq!(r.run(&x), p.run(&x));
        assert_eq!(flatten_prog(&r), p);
        assert!(lib.program_bits(&r) < lib.program_bits(&p));
    }

    #[test]
    fn search_uses_library_primitive() {
        // y = Upscale(2)(CropBbox(x)): needs 2 base ops, 1 library op.
        let mut lib = Library::default();
        lib.entries.push(vec![Slot::Op(CropBbox), Slot::Free(6)]);
        let mk = |x: Grid| {
            let y = prog(vec![CropBbox, Upscale(2)]).run(&x).unwrap();
            (x, y)
        };
        let train = vec![mk(Grid::from_rows(&[&[0, 0, 0], &[0, 1, 2], &[0, 3, 0]])), mk(Grid::from_rows(&[&[5, 0, 0, 0], &[0, 0, 0, 0], &[0, 0, 0, 6]]))];
        let b = Budget::default();
        let base = search_ops(&train, &[], &Prior::uniform(), &all_ops(), 1, &b);
        assert!(base.found.is_empty());
        let ops: Vec<Op> = all_ops().into_iter().chain(lib.all_instances()).collect();
        let r = search_ops(&train, &[], &Prior::uniform_lib(&lib.vars()), &ops, 1, &b);
        let p = &r.found[0];
        assert!(matches!(p.ops[0], Lib { id: 0, var: 0, .. }));
        assert_eq!(flatten_prog(p), prog(vec![CropBbox, Upscale(2)]));
    }
}
