//! Tiny grid DSL plus exhaustive program search ranked by description length.
//!
//! A program is a chain of up to `MAX_DEPTH` primitives, optionally followed by
//! a global color remap learned from the train pairs. The empty chain is identity.
//! Background is color 0 everywhere (the ARC convention).

use crate::Grid;

pub const MAX_DEPTH: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Rot90,
    Rot180,
    Rot270,
    FlipH,
    FlipV,
    Transpose,
    Upscale(u8),
    Tile(u8, u8),
    CropBbox,
    Largest,
    Smallest,
    /// 0 down, 1 up, 2 right, 3 left.
    Gravity(u8),
}

/// Primitive families an op name is drawn from: 12 ops + color map.
pub const FAMILIES: [&str; 13] = [
    "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "upscale", "tile", "crop_bbox",
    "largest", "smallest", "gravity", "color_map",
];

/// Every concrete op the search tries, in DFS order.
pub fn all_ops() -> Vec<Op> {
    use Op::*;
    let mut v = vec![Rot90, Rot180, Rot270, FlipH, FlipV, Transpose];
    v.extend((2..=5).map(Upscale));
    for a in 1..=4 {
        for b in 1..=4 {
            if (a, b) != (1, 1) {
                v.push(Tile(a, b));
            }
        }
    }
    v.extend([CropBbox, Largest, Smallest]);
    v.extend((0..4).map(Gravity));
    v
}

impl Op {
    pub fn family(self) -> usize {
        use Op::*;
        match self {
            Rot90 => 0,
            Rot180 => 1,
            Rot270 => 2,
            FlipH => 3,
            FlipV => 4,
            Transpose => 5,
            Upscale(_) => 6,
            Tile(..) => 7,
            CropBbox => 8,
            Largest => 9,
            Smallest => 10,
            Gravity(_) => 11,
        }
    }

    /// Bits: the family name plus its integer parameters.
    pub fn bits(self) -> f64 {
        let param = match self {
            Op::Upscale(_) => 2.0, // k in 2..=5
            Op::Tile(..) => 4.0,   // (a, b) in 1..=4 squared
            Op::Gravity(_) => 2.0, // 4 directions
            _ => 0.0,
        };
        (FAMILIES.len() as f64).log2() + param
    }

    pub fn apply(self, g: &Grid) -> Option<Grid> {
        use Op::*;
        let (h, w) = (g.h, g.w);
        let remap = |oh: usize, ow: usize, f: &dyn Fn(usize, usize) -> u8| -> Option<Grid> {
            if oh == 0 || ow == 0 || oh > 30 || ow > 30 {
                return None;
            }
            let mut o = Grid::new(oh, ow, 0);
            for r in 0..oh {
                for c in 0..ow {
                    o.set(r, c, f(r, c));
                }
            }
            Some(o)
        };
        match self {
            Rot90 => remap(w, h, &|r, c| g.get(h - 1 - c, r)),
            Rot180 => remap(h, w, &|r, c| g.get(h - 1 - r, w - 1 - c)),
            Rot270 => remap(w, h, &|r, c| g.get(c, w - 1 - r)),
            FlipH => remap(h, w, &|r, c| g.get(r, w - 1 - c)),
            FlipV => remap(h, w, &|r, c| g.get(h - 1 - r, c)),
            Transpose => remap(w, h, &|r, c| g.get(c, r)),
            Upscale(k) => {
                let k = k as usize;
                remap(h * k, w * k, &|r, c| g.get(r / k, c / k))
            }
            Tile(a, b) => remap(h * a as usize, w * b as usize, &|r, c| g.get(r % h, c % w)),
            CropBbox => {
                let cells = (0..h * w).filter(|&i| g.c[i] != 0);
                bbox(cells.map(|i| (i / w, i % w))).and_then(|b| crop(g, b))
            }
            Largest | Smallest => {
                let comps = components(g);
                let pick = if self == Largest {
                    comps.iter().rev().max_by_key(|c| c.len()) // rev: ties go to first in scan order
                } else {
                    comps.iter().rev().min_by_key(|c| c.len())
                }?;
                crop(g, bbox(pick.iter().copied())?)
            }
            Gravity(0) => Some(gravity_down(g)),
            Gravity(1) => FlipV.apply(&gravity_down(&FlipV.apply(g)?)),
            Gravity(2) => Transpose.apply(&gravity_down(&Transpose.apply(g)?)),
            Gravity(_) => Transpose.apply(&Gravity(1).apply(&Transpose.apply(g)?)?),
        }
    }
}

type Bbox = (usize, usize, usize, usize); // r0, c0, r1, c1 inclusive

fn bbox(cells: impl Iterator<Item = (usize, usize)>) -> Option<Bbox> {
    cells.fold(None, |b, (r, c)| {
        Some(match b {
            None => (r, c, r, c),
            Some((r0, c0, r1, c1)) => (r0.min(r), c0.min(c), r1.max(r), c1.max(c)),
        })
    })
}

fn crop(g: &Grid, (r0, c0, r1, c1): Bbox) -> Option<Grid> {
    let mut o = Grid::new(r1 - r0 + 1, c1 - c0 + 1, 0);
    for r in r0..=r1 {
        for c in c0..=c1 {
            o.set(r - r0, c - c0, g.get(r, c));
        }
    }
    Some(o)
}

/// 4-connected same-color components of non-background cells, in scan order.
fn components(g: &Grid) -> Vec<Vec<(usize, usize)>> {
    let mut seen = vec![false; g.h * g.w];
    let mut out = Vec::new();
    for start in 0..g.h * g.w {
        if seen[start] || g.c[start] == 0 {
            continue;
        }
        let col = g.c[start];
        let mut comp = Vec::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            let (r, c) = (i / g.w, i % g.w);
            comp.push((r, c));
            let mut push = |j: usize| {
                if !seen[j] && g.c[j] == col {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if r > 0 { push(i - g.w); }
            if r + 1 < g.h { push(i + g.w); }
            if c > 0 { push(i - 1); }
            if c + 1 < g.w { push(i + 1); }
        }
        out.push(comp);
    }
    out
}

/// Non-background cells in each column slide to the bottom, keeping their order.
fn gravity_down(g: &Grid) -> Grid {
    let mut o = Grid::new(g.h, g.w, 0);
    for c in 0..g.w {
        let mut r_out = g.h;
        for r in (0..g.h).rev() {
            if g.get(r, c) != 0 {
                r_out -= 1;
                o.set(r_out, c, g.get(r, c));
            }
        }
    }
    o
}

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub ops: Vec<Op>,
    /// Learned global color remap, applied last. Unseen colors map to themselves.
    pub cmap: Option<[u8; 10]>,
}

impl Program {
    /// Description length in bits: op names + integer params + learned remap entries.
    pub fn bits(&self) -> f64 {
        let ops: f64 = self.ops.iter().map(|o| o.bits()).sum();
        let cmap = self.cmap.map_or(0.0, |m| {
            let changed = (0..10).filter(|&i| m[i] != i as u8).count() as f64;
            // name + count of changed entries + (source, target) per entry
            (FAMILIES.len() as f64).log2() + 11f64.log2() + changed * (10f64.log2() + 9f64.log2())
        });
        ops + cmap
    }

    pub fn run(&self, g: &Grid) -> Option<Grid> {
        let mut g = g.clone();
        for op in &self.ops {
            g = op.apply(&g)?;
        }
        if let Some(m) = self.cmap {
            g.c.iter_mut().for_each(|v| *v = m[*v as usize]);
        }
        Some(g)
    }

    pub fn families(&self) -> Vec<usize> {
        let mut f: Vec<usize> = self.ops.iter().map(|o| o.family()).collect();
        if self.cmap.is_some() {
            f.push(12);
        }
        f.sort();
        f.dedup();
        f
    }

    pub fn describe(&self) -> String {
        let mut s: Vec<String> = self.ops.iter().map(|o| format!("{o:?}")).collect();
        if self.cmap.is_some() {
            s.push("ColorMap".into());
        }
        if s.is_empty() { "Identity".into() } else { s.join(" > ") }
    }
}

/// Learn a color function mapping every `xs[i]` cell to `ys[i]`. None if sizes
/// differ, the mapping conflicts, or it is the identity (no remap needed).
pub fn learn_cmap(xs: &[Grid], ys: &[&Grid]) -> Option<[u8; 10]> {
    let mut m = [255u8; 10];
    for (x, y) in xs.iter().zip(ys) {
        if (x.h, x.w) != (y.h, y.w) {
            return None;
        }
        for (&a, &b) in x.c.iter().zip(&y.c) {
            if m[a as usize] == 255 {
                m[a as usize] = b;
            } else if m[a as usize] != b {
                return None;
            }
        }
    }
    for (i, v) in m.iter_mut().enumerate() {
        if *v == 255 {
            *v = i as u8;
        }
    }
    (m != [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]).then_some(m)
}

/// Every program up to `max_depth` that reproduces all train pairs, in DFS
/// discovery order (the "first found" order).
pub fn search(train: &[(Grid, Grid)], max_depth: usize) -> Vec<Program> {
    let ops = all_ops();
    let xs: Vec<Grid> = train.iter().map(|p| p.0.clone()).collect();
    let ys: Vec<&Grid> = train.iter().map(|p| &p.1).collect();
    let mut found = Vec::new();
    dfs(&ops, &xs, &ys, &mut Vec::new(), max_depth, &mut found);
    found
}

fn dfs(ops: &[Op], cur: &[Grid], ys: &[&Grid], chain: &mut Vec<Op>, left: usize, found: &mut Vec<Program>) {
    if cur.iter().zip(ys).all(|(a, b)| a == *b) {
        found.push(Program { ops: chain.clone(), cmap: None });
    } else if let Some(m) = learn_cmap(cur, ys) {
        found.push(Program { ops: chain.clone(), cmap: Some(m) });
    }
    if left == 0 {
        return;
    }
    for &op in ops {
        let Some(next) = cur.iter().map(|g| op.apply(g)).collect::<Option<Vec<_>>>() else { continue };
        if next == cur {
            continue; // no-op on every train input: strictly longer duplicate
        }
        chain.push(op);
        dfs(ops, &next, ys, chain, left - 1, found);
        chain.pop();
    }
}

/// Up to `k` distinct predictions for `input`, taking programs in the given order.
pub fn attempts(progs: &[&Program], input: &Grid, k: usize) -> Vec<(Grid, usize)> {
    let mut out: Vec<(Grid, usize)> = Vec::new();
    for (i, p) in progs.iter().enumerate() {
        if out.len() == k {
            break;
        }
        if let Some(g) = p.run(input) {
            if !out.iter().any(|(o, _)| *o == g) {
                out.push((g, i));
            }
        }
    }
    out
}

/// Programs sorted by bits; stable, so ties keep discovery order.
pub fn mdl_order(found: &[Program]) -> Vec<&Program> {
    let mut v: Vec<&Program> = found.iter().collect();
    v.sort_by(|a, b| a.bits().total_cmp(&b.bits()));
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use Op::*;

    fn g(rows: &[&[u8]]) -> Grid {
        Grid::from_rows(rows)
    }

    #[test]
    fn geometric() {
        let a = g(&[&[1, 2, 3], &[4, 5, 6]]);
        assert_eq!(Rot90.apply(&a).unwrap(), g(&[&[4, 1], &[5, 2], &[6, 3]]));
        assert_eq!(Rot180.apply(&a).unwrap(), g(&[&[6, 5, 4], &[3, 2, 1]]));
        assert_eq!(Rot270.apply(&a).unwrap(), g(&[&[3, 6], &[2, 5], &[1, 4]]));
        assert_eq!(FlipH.apply(&a).unwrap(), g(&[&[3, 2, 1], &[6, 5, 4]]));
        assert_eq!(FlipV.apply(&a).unwrap(), g(&[&[4, 5, 6], &[1, 2, 3]]));
        assert_eq!(Transpose.apply(&a).unwrap(), g(&[&[1, 4], &[2, 5], &[3, 6]]));
        assert_eq!(Program { ops: vec![], cmap: None }.run(&a).unwrap(), a);
    }

    #[test]
    fn scale_and_tile() {
        let a = g(&[&[1, 2]]);
        assert_eq!(Upscale(2).apply(&a).unwrap(), g(&[&[1, 1, 2, 2], &[1, 1, 2, 2]]));
        assert_eq!(Tile(2, 2).apply(&a).unwrap(), g(&[&[1, 2, 1, 2], &[1, 2, 1, 2]]));
        assert!(Upscale(5).apply(&Grid::new(7, 7, 1)).is_none()); // > 30
    }

    #[test]
    fn crop_and_objects() {
        let a = g(&[&[0, 0, 0, 0], &[0, 3, 3, 0], &[0, 3, 0, 0], &[0, 0, 0, 5]]);
        assert_eq!(CropBbox.apply(&a).unwrap(), g(&[&[3, 3, 0], &[3, 0, 0], &[0, 0, 5]]));
        assert_eq!(Largest.apply(&a).unwrap(), g(&[&[3, 3], &[3, 0]]));
        assert_eq!(Smallest.apply(&a).unwrap(), g(&[&[5]]));
        assert!(CropBbox.apply(&Grid::new(2, 2, 0)).is_none());
    }

    #[test]
    fn gravity() {
        let a = g(&[&[1, 0], &[0, 2], &[3, 0]]);
        assert_eq!(Gravity(0).apply(&a).unwrap(), g(&[&[0, 0], &[1, 0], &[3, 2]]));
        assert_eq!(Gravity(1).apply(&a).unwrap(), g(&[&[1, 2], &[3, 0], &[0, 0]]));
        assert_eq!(Gravity(2).apply(&a).unwrap(), g(&[&[0, 1], &[0, 2], &[0, 3]]));
        assert_eq!(Gravity(3).apply(&a).unwrap(), g(&[&[1, 0], &[2, 0], &[3, 0]]));
    }

    #[test]
    fn color_map() {
        let x = g(&[&[1, 2], &[0, 1]]);
        let y = g(&[&[7, 2], &[0, 7]]);
        let m = learn_cmap(&[x.clone()], &[&y]).unwrap();
        assert_eq!(Program { ops: vec![], cmap: Some(m) }.run(&x).unwrap(), y);
        assert!(learn_cmap(&[x.clone()], &[&g(&[&[7, 2], &[0, 8]])]).is_none()); // conflict
        assert!(learn_cmap(&[x.clone()], &[&x]).is_none()); // identity
    }

    #[test]
    fn finds_composed_rule() {
        // Hidden rule: rotate 90, upscale x2, recolor 1 -> 4.
        let truth = Program { ops: vec![Rot90, Upscale(2)], cmap: None };
        let mk = |x: Grid| {
            let mut y = truth.run(&x).unwrap();
            y.c.iter_mut().for_each(|v| if *v == 1 { *v = 4 });
            (x, y)
        };
        let train = vec![mk(g(&[&[1, 2], &[0, 3]])), mk(g(&[&[1, 1, 0], &[2, 0, 3]]))];
        let (tx, ty) = mk(g(&[&[3, 1], &[1, 2], &[0, 0]]));
        let found = search(&train, MAX_DEPTH);
        let best = mdl_order(&found)[0];
        assert_eq!(best.ops, vec![Rot90, Upscale(2)]);
        assert!(best.cmap.is_some());
        assert_eq!(best.run(&tx).unwrap(), ty);
    }

    #[test]
    fn mdl_prefers_shorter() {
        // Rot180 and FlipH > FlipV both fit; MDL must pick the single op.
        let x = g(&[&[1, 2, 0], &[0, 3, 4]]);
        let train = vec![(x.clone(), Rot180.apply(&x).unwrap())];
        let found = search(&train, MAX_DEPTH);
        assert!(found.iter().any(|p| p.ops == vec![FlipH, FlipV]));
        let order = mdl_order(&found);
        assert_eq!(order[0].ops, vec![Rot180]);
        assert!(order[0].bits() < Program { ops: vec![FlipH, FlipV], cmap: None }.bits());
    }
}
