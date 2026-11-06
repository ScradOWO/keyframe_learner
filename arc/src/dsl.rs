//! Grid DSL plus best-first program search ranked by description length.
//!
//! A program is a chain of up to `MAX_DEPTH` primitives, optionally ended by a
//! learned finisher: a global color remap (`cmap`) or a per-object recolor table
//! (`Op::Recolor`, `Op::Local`). The empty chain is identity. Background is
//! inferred per grid: 0 if present, else the most common color (see `bg`).
//!
//! Search is lazy best-first over a `Prior` (bits per primitive given the previous
//! one), with a time budget. States (outputs on every train and test input) are
//! deduplicated; a duplicate that fits the train pairs is still recorded as an
//! alternative program, so rankings have something to choose between.

use crate::Grid;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering as AtOrd};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MAX_DEPTH: usize = 3;
/// Object criteria, recolor keys, split picks and overlay logics.
pub const NCRIT: u8 = 9;
pub const NKEY: u8 = 13;
pub const NPICK: u8 = 8;
pub const NLOGIC: u8 = 7;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    Rot90,
    Rot180,
    Rot270,
    FlipH,
    FlipV,
    Transpose,
    Upscale(u8),
    Tile(u8, u8),
    /// Inverse of upscale: each k x k block becomes its most common color.
    Downscale(u8),
    CropBbox,
    Largest,
    Smallest,
    /// 0 down, 1 up, 2 right, 3 left.
    Gravity(u8),
    /// Object ops: (kind, criterion). Kind bit 1 = 8-connected, bit 2 = multi-color.
    /// Select crops to the single matching object; Keep/Remove erase in place.
    Select(u8, u8),
    Keep(u8, u8),
    Remove(u8, u8),
    /// Whole objects slide rigidly until blocked; directions as `Gravity`.
    ObjGravity(u8),
    /// Cells of color m are unknown; fill them from mirror/rotation symmetries.
    SymFill(u8),
    /// SymFill, then crop to where color m was.
    SymCrop(u8),
    /// Rays from isolated pixels: (direction set, stop at first non-background).
    Rays(u8, bool),
    /// Join same-color pixels on a row (0), column (1), both (2), diagonal (3),
    /// anti-diagonal (4) or all four (5).
    Connect(u8),
    /// Background cells not reachable from the border get color c.
    FillEnclosed(u8),
    /// Split (0 separator lines, 1 left|right, 2 top/bottom, 3 empty lines), then pick one cell.
    SplitPick(u8, u8),
    /// Split, then combine equal-size cells: AND/OR/XOR/NOR/DIFF as a 1-on-0 mask,
    /// or stack colors (first or last non-background wins).
    Overlay(u8, u8),
    /// 0 [g|flip], 1 [flip|g], 2 [g/flip], 3 [flip/g], 4 four-way mirror.
    Mirror(u8),
    /// Fractal: place the grid at each (inverted: each background) cell.
    Kron(bool),
    /// Translate everything one cell; directions as `Gravity`.
    Shift(u8),
    /// Crop to the smallest tile the grid repeats with.
    Period,
    /// Background cells next to (diag: 8-, else 4-adjacent) a non-background cell get color c.
    Halo(u8, bool),
    /// Cells of color m are unknown; fill them from the smallest translation
    /// period (rows x columns, or diagonal) that all known cells agree with.
    PeriodFill(u8),
    // ---- v5 ops, chosen from training failures ----
    /// Upscale by the number of non-background colors.
    UpscaleN,
    /// Background cells inside each object's bbox (8-connected, multi-color) get color c.
    BboxFill(u8),
    /// Drop every row equal to the row above, then every column equal to the one on its left.
    Dedup,
    /// Fixed-size crop: (corner 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right, h, w).
    CropCorner(u8, u8, u8),
    /// Repeat the non-background band of rows (0) or columns (1) with its smallest period across the grid.
    PeriodTile(u8),
    /// All-background rows and columns get color c.
    FillLines(u8),
    /// Swap the two colors of a 2-color grid (else the two non-background colors).
    Swap,
    /// Background cells copy a transformed self: 0 flip_h, 1 flip_v, 2 both, 3 rot180, 4 transpose.
    SymOr(u8),
    /// Non-background colors as a strip sorted by cell count (desc): (column 0 / row 1) x (all / skip the top).
    ColorCount(u8),
    /// Finisher only: learned stamp per (color, bbox h, bbox w) of each 8-connected
    /// one-color object: the 5x5 window from (r0 - 1, c0 - 1); 255 = leave as is.
    Stamp(Arc<[([u8; 3], [u8; 25])]>),
    /// Finisher only: (kind, key, table key -> color; 255 = unseen).
    /// Kinds 0-3 are objects (see Select); kind 4 is background regions.
    Recolor(u8, u8, [u8; 16]),
    /// Finisher only: learned 3x3 neighborhood -> color table (10 = off-grid).
    /// A neighborhood not seen in training keeps its color.
    Local(Arc<[([u8; 9], u8)]>),
    /// Library primitive `id` learned in sleep: runs `body` in order. `var` is
    /// this instance among the entry's `nvar` (a free slot's variants, or 1).
    Lib { id: u16, var: u16, nvar: u16, body: Arc<[Op]> },
}

/// Primitive families; an op's bits are the family name plus its parameters.
pub const FAMILIES: [&str; 43] = [
    "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "upscale", "tile", "downscale",
    "crop_bbox", "largest", "smallest", "gravity", "select", "keep", "remove", "obj_gravity",
    "sym_fill", "sym_crop", "rays", "connect", "fill_enclosed", "split_pick", "overlay", "mirror",
    "kron", "shift", "period", "halo", "period_fill", "upscale_n", "bbox_fill", "dedup",
    "crop_corner", "period_tile", "fill_lines", "swap", "sym_or", "color_count", "stamp",
    "recolor", "local", "color_map",
];
pub const NF: usize = FAMILIES.len();
pub const COLOR_MAP: usize = NF - 1;
/// Token ids beyond the families: END closes a program, START opens it.
pub const END: usize = NF;
pub const START: usize = NF + 1;

/// Every concrete chain op the search tries (Recolor is learned, not enumerated).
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
    v.extend((2..=5).map(Downscale));
    v.extend([CropBbox, Largest, Smallest]);
    v.extend((0..4).map(Gravity));
    for k in 0..4 {
        for c in 0..NCRIT {
            v.extend([Select(k, c), Keep(k, c), Remove(k, c)]);
        }
    }
    v.extend((0..4).map(ObjGravity));
    for m in 0..10 {
        v.extend([SymFill(m), SymCrop(m)]);
    }
    for d in 0..DIRS.len() as u8 {
        v.extend([Rays(d, true), Rays(d, false)]);
    }
    v.extend((0..6).map(Connect));
    v.extend((0..4).map(Shift));
    v.push(Period);
    v.extend((0..10).map(PeriodFill));
    for c in 0..10 {
        v.extend([Halo(c, false), Halo(c, true)]);
    }
    v.extend((0..10).map(FillEnclosed));
    for s in 0..4 {
        v.extend((0..NPICK).map(|p| SplitPick(s, p)));
        v.extend((0..NLOGIC).map(|l| Overlay(s, l)));
    }
    v.extend((0..6).map(Mirror));
    v.extend([Kron(false), Kron(true)]);
    v.extend([UpscaleN, Dedup, Swap]);
    for c in 0..10 {
        v.extend([BboxFill(c), FillLines(c)]);
    }
    for k in 0..4 {
        v.extend((0..16).map(|s| CropCorner(k, s / 4 + 1, s % 4 + 1)));
    }
    v.extend((0..2).map(PeriodTile));
    v.extend((0..5).map(SymOr));
    v.extend((0..4).map(ColorCount));
    v
}

const DIRS: [&[(i32, i32)]; 9] = [
    &[(1, 0)],
    &[(-1, 0)],
    &[(0, 1)],
    &[(0, -1)],
    &[(0, 1), (0, -1)],
    &[(1, 0), (-1, 0)],
    &[(1, 0), (-1, 0), (0, 1), (0, -1)],
    &[(1, 1), (1, -1), (-1, 1), (-1, -1)],
    &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)],
];

impl Op {
    pub fn family(&self) -> usize {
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
            Downscale(_) => 8,
            CropBbox => 9,
            Largest => 10,
            Smallest => 11,
            Gravity(_) => 12,
            Select(..) => 13,
            Keep(..) => 14,
            Remove(..) => 15,
            ObjGravity(_) => 16,
            SymFill(_) => 17,
            SymCrop(_) => 18,
            Rays(..) => 19,
            Connect(_) => 20,
            FillEnclosed(_) => 21,
            SplitPick(..) => 22,
            Overlay(..) => 23,
            Mirror(_) => 24,
            Kron(_) => 25,
            Shift(_) => 26,
            Period => 27,
            Halo(..) => 28,
            PeriodFill(_) => 29,
            UpscaleN => 30,
            BboxFill(_) => 31,
            Dedup => 32,
            CropCorner(..) => 33,
            PeriodTile(_) => 34,
            FillLines(_) => 35,
            Swap => 36,
            SymOr(_) => 37,
            ColorCount(_) => 38,
            Stamp(_) => 39,
            Recolor(..) => 40,
            Local(_) => 41,
            Lib { id, .. } => START + 1 + *id as usize,
        }
    }

    /// (index of this variant within its family, number of variants).
    pub fn variant(&self) -> (usize, usize) {
        use Op::*;
        let u = |x: u8| x as usize;
        match *self {
            Upscale(k) | Downscale(k) => (u(k) - 2, 4),
            Gravity(d) | ObjGravity(d) | Shift(d) => (u(d), 4),
            Tile(a, b) => ((u(a) - 1) * 4 + u(b) - 2, 15), // (1, 1) is excluded
            Select(k, c) | Keep(k, c) | Remove(k, c) => (u(k) * u(NCRIT) + u(c), 4 * u(NCRIT)),
            SymFill(m) | SymCrop(m) | FillEnclosed(m) | PeriodFill(m) | BboxFill(m) | FillLines(m) => (u(m), 10),
            Rays(d, stop) => (u(d) * 2 + stop as usize, 2 * DIRS.len()),
            Connect(k) => (u(k), 6),
            Halo(c, d) => (u(c) * 2 + d as usize, 20),
            SplitPick(s, p) => (u(s) * u(NPICK) + u(p), 4 * u(NPICK)),
            Overlay(s, l) => (u(s) * u(NLOGIC) + u(l), 4 * u(NLOGIC)),
            Mirror(k) => (u(k), 6),
            CropCorner(k, a, b) => (u(k) * 16 + (u(a) - 1) * 4 + u(b) - 1, 64),
            PeriodTile(k) => (u(k), 2),
            SymOr(k) => (u(k), 5),
            ColorCount(k) => (u(k), 4),
            Kron(b) => (b as usize, 2),
            Recolor(k, key, _) => (u(k) * u(NKEY) + u(key), 5 * u(NKEY)),
            Lib { var, nvar, .. } => (var as usize, nvar as usize),
            _ => (0, 1),
        }
    }

    /// Bits for learned tables: Recolor entries, or Local changed neighborhoods.
    pub fn table_bits(&self) -> f64 {
        match self {
            Op::Recolor(_, _, t) => t.iter().filter(|&&v| v != 255).count() as f64 * 10f64.log2(),
            // each changed entry: a 3x3 key over 11 symbols plus the new color
            Op::Local(t) => t.iter().filter(|(k, v)| k[4] != *v).count() as f64 * (9.0 * 11f64.log2() + 10f64.log2()),
            // each key: color and bbox size; each changed window cell: position plus color
            Op::Stamp(t) => t.iter().map(|(_, s)| 10f64.log2() + 4.0 + s.iter().filter(|&&v| v != 255).count() as f64 * (25f64.log2() + 10f64.log2())).sum(),
            _ => 0.0,
        }
    }

    /// Uniform bits for the parameters (which variant of the family) plus tables.
    pub fn param_bits(&self) -> f64 {
        (self.variant().1 as f64).log2() + self.table_bits()
    }

    /// Uniform-prior bits of this op alone: family name plus parameters.
    pub fn bits(&self) -> f64 {
        ((NF + 1) as f64).log2() + self.param_bits()
    }

    pub fn apply(&self, g: &Grid) -> Option<Grid> {
        use Op::*;
        let (h, w) = (g.h, g.w);
        if let Local(t) = self {
            let mut o = g.clone();
            for i in 0..h * w {
                let k = patch(g, i / w, i % w);
                o.c[i] = t.binary_search_by(|e| e.0.cmp(&k)).map_or(g.c[i], |j| t[j].1);
            }
            return Some(o);
        }
        if let Lib { body, .. } = self {
            return body.iter().try_fold(g.clone(), |g, o| o.apply(&g));
        }
        match *self {
            Rot90 => build(w, h, |r, c| g.get(h - 1 - c, r)),
            Rot180 => build(h, w, |r, c| g.get(h - 1 - r, w - 1 - c)),
            Rot270 => build(w, h, |r, c| g.get(c, w - 1 - r)),
            FlipH => build(h, w, |r, c| g.get(r, w - 1 - c)),
            FlipV => build(h, w, |r, c| g.get(h - 1 - r, c)),
            Transpose => build(w, h, |r, c| g.get(c, r)),
            Upscale(k) => {
                let k = k as usize;
                build(h * k, w * k, |r, c| g.get(r / k, c / k))
            }
            Tile(a, b) => build(h * a as usize, w * b as usize, |r, c| g.get(r % h, c % w)),
            Downscale(k) => {
                let k = k as usize;
                if h % k != 0 || w % k != 0 {
                    return None;
                }
                build(h / k, w / k, |r, c| {
                    let mut n = [0usize; 10];
                    (0..k * k).for_each(|i| n[g.get(r * k + i / k, c * k + i % k) as usize] += 1);
                    (0..10u8).max_by_key(|&i| (n[i as usize], std::cmp::Reverse(i))).unwrap()
                })
            }
            CropBbox => {
                let b = bg(g);
                let cells = (0..h * w).filter(|&i| g.c[i] != b);
                bbox(cells.map(|i| (i / w, i % w))).and_then(|b| crop(g, b))
            }
            Largest | Smallest => {
                let comps = objects(g, bg(g), false, false);
                let pick = if *self == Largest {
                    comps.iter().rev().max_by_key(|c| c.len()) // rev: ties go to first in scan order
                } else {
                    comps.iter().rev().min_by_key(|c| c.len())
                }?;
                crop(g, bbox(pick.iter().copied())?)
            }
            Gravity(d) => via_down(g, d, gravity_down),
            ObjGravity(d) => via_down(g, d, obj_gravity_down),
            Select(k, cr) => {
                let infos = obj_infos(g, bg(g), k);
                let mut sel = infos.iter().filter(|o| crit(cr, o));
                match (sel.next(), sel.next()) {
                    (Some(o), None) => crop(g, o.bbox),
                    _ => None,
                }
            }
            Keep(k, cr) | Remove(k, cr) => {
                let b = bg(g);
                let keep = matches!(self, Keep(..));
                let mut o = g.clone();
                let mut any = false;
                for inf in obj_infos(g, b, k) {
                    let hit = crit(cr, &inf);
                    any |= hit;
                    if hit != keep {
                        inf.cells.iter().for_each(|&(r, c)| o.set(r, c, b));
                    }
                }
                any.then_some(o)
            }
            SymFill(m) => sym_fill(g, m),
            SymCrop(m) => {
                let bb = bbox((0..h * w).filter(|&i| g.c[i] == m).map(|i| (i / w, i % w)))?;
                crop(&sym_fill(g, m)?, bb)
            }
            Rays(d, stop) => rays(g, d as usize, stop),
            Connect(k) => Some(connect(g, k)),
            FillEnclosed(col) => fill_enclosed(g, col),
            SplitPick(s, p) => split_pick(g, s, p),
            Overlay(s, l) => overlay(g, s, l),
            Mirror(k) => {
                let (fh, fv) = (FlipH.apply(g)?, FlipV.apply(g)?);
                match k {
                    0 => hcat(g, &fh),
                    1 => hcat(&fh, g),
                    2 => vcat(g, &fv),
                    3 => vcat(&fv, g),
                    4 => vcat(&hcat(g, &fh)?, &hcat(&fv, &Rot180.apply(g)?)?),
                    _ => vcat(&hcat(g, &Rot90.apply(g)?)?, &hcat(&Rot270.apply(g)?, &Rot180.apply(g)?)?),
                }
            }
            Kron(inv) => {
                let b = bg(g);
                build(h * h, w * w, |r, c| {
                    let on = g.get(r / h, c / w) != b;
                    if on != inv { g.get(r % h, c % w) } else { b }
                })
            }
            Shift(d) => {
                let b = bg(g);
                let (dr, dc) = [(1, 0), (-1, 0), (0, 1), (0, -1)][d as usize];
                build(h, w, |r, c| {
                    let (rr, cc) = (r as i32 - dr, c as i32 - dc);
                    if rr < 0 || cc < 0 || rr >= h as i32 || cc >= w as i32 { b } else { g.get(rr as usize, cc as usize) }
                })
            }
            Period => {
                let ph = (1..=h).find(|&p| (p..h).all(|r| (0..w).all(|c| g.get(r, c) == g.get(r - p, c))))?;
                let pw = (1..=w).find(|&p| (0..h).all(|r| (p..w).all(|c| g.get(r, c) == g.get(r, c - p))))?;
                if (ph, pw) == (h, w) {
                    return None;
                }
                crop(g, (0, 0, ph - 1, pw - 1))
            }
            Halo(col, diag) => {
                let b = bg(g);
                if col == b {
                    return None;
                }
                let (hi, wi) = (h as i32, w as i32);
                build(h, w, |r, c| {
                    let v = g.get(r, c);
                    let near = DIRS[8].iter().filter(|(dr, dc)| diag || dr * dc == 0).any(|(dr, dc)| {
                        let (rr, cc) = (r as i32 + dr, c as i32 + dc);
                        rr >= 0 && cc >= 0 && rr < hi && cc < wi && g.get(rr as usize, cc as usize) != b
                    });
                    if v == b && near { col } else { v }
                })
            }
            PeriodFill(m) => period_fill(g, m),
            UpscaleN => {
                let b = bg(g);
                let k = (0..10u8).filter(|v| *v != b && g.c.contains(v)).count();
                if k < 2 {
                    return None;
                }
                Upscale(k as u8).apply(g)
            }
            BboxFill(col) => {
                let b = bg(g);
                if col == b {
                    return None;
                }
                let mut o = g.clone();
                for cells in objects(g, b, true, true) {
                    let (r0, c0, r1, c1) = bbox(cells.into_iter())?;
                    (r0..=r1).flat_map(|r| (c0..=c1).map(move |c| (r, c))).filter(|&(r, c)| g.get(r, c) == b).for_each(|(r, c)| o.set(r, c, col));
                }
                Some(o)
            }
            Dedup => {
                let rows: Vec<usize> = (0..h).filter(|&r| r == 0 || (0..w).any(|c| g.get(r, c) != g.get(r - 1, c))).collect();
                let cols: Vec<usize> = (0..w).filter(|&c| c == 0 || (0..h).any(|r| g.get(r, c) != g.get(r, c - 1))).collect();
                build(rows.len(), cols.len(), |r, c| g.get(rows[r], cols[c]))
            }
            CropCorner(k, a, b) => {
                let (a, b) = (a as usize, b as usize);
                if a > h || b > w || (a, b) == (h, w) {
                    return None;
                }
                let (r0, c0) = (if k >= 2 { h - a } else { 0 }, if k % 2 == 1 { w - b } else { 0 });
                crop(g, (r0, c0, r0 + a - 1, c0 + b - 1))
            }
            PeriodTile(0) => period_tile_rows(g),
            PeriodTile(_) => Transpose.apply(&period_tile_rows(&Transpose.apply(g)?)?),
            FillLines(col) => {
                let b = bg(g);
                if col == b {
                    return None;
                }
                let er: Vec<bool> = (0..h).map(|r| (0..w).all(|c| g.get(r, c) == b)).collect();
                let ec: Vec<bool> = (0..w).map(|c| (0..h).all(|r| g.get(r, c) == b)).collect();
                build(h, w, |r, c| if er[r] || ec[c] { col } else { g.get(r, c) })
            }
            Swap => {
                let b = bg(g);
                let all: Vec<u8> = (0..10u8).filter(|v| g.c.contains(v)).collect();
                let nb: Vec<u8> = all.iter().copied().filter(|&v| v != b).collect();
                let (x, y) = match (all.len(), nb.len()) {
                    (2, _) => (all[0], all[1]),
                    (_, 2) => (nb[0], nb[1]),
                    _ => return None,
                };
                build(h, w, |r, c| match g.get(r, c) {
                    v if v == x => y,
                    v if v == y => x,
                    v => v,
                })
            }
            SymOr(k) => {
                let b = bg(g);
                let ts: Vec<Grid> = match k {
                    0 => vec![FlipH.apply(g)?],
                    1 => vec![FlipV.apply(g)?],
                    2 => vec![FlipH.apply(g)?, FlipV.apply(g)?, Rot180.apply(g)?],
                    3 => vec![Rot180.apply(g)?],
                    _ if h == w => vec![Transpose.apply(g)?],
                    _ => return None,
                };
                build(h, w, |r, c| std::iter::once(g).chain(&ts).map(|t| t.get(r, c)).find(|&v| v != b).unwrap_or(b))
            }
            ColorCount(k) => {
                let b = bg(g);
                let mut n: Vec<(usize, u8)> = (0..10u8).filter(|&v| v != b).map(|v| (g.c.iter().filter(|&&x| x == v).count(), v)).filter(|x| x.0 > 0).collect();
                n.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
                if n.windows(2).any(|p| p[0].0 == p[1].0) {
                    return None; // ties make the order ambiguous
                }
                let n = if k >= 2 { n.get(1..)? } else { &n[..] };
                let col = build(n.len(), 1, |r, _| n[r].1)?;
                if k % 2 == 0 { Some(col) } else { Transpose.apply(&col) }
            }
            Stamp(ref t) => {
                let b = bg(g);
                let mut o = g.clone();
                for cells in objects(g, b, true, false) {
                    let (r0, c0, r1, c1) = bbox(cells.iter().copied())?;
                    let key = [g.get(cells[0].0, cells[0].1), (r1 - r0 + 1) as u8, (c1 - c0 + 1) as u8];
                    let Ok(j) = t.binary_search_by(|e| e.0.cmp(&key)) else { continue };
                    for (i, &v) in t[j].1.iter().enumerate() {
                        let (r, c) = (r0 as i32 - 1 + i as i32 / 5, c0 as i32 - 1 + i as i32 % 5);
                        if v == 255 || r < 0 || c < 0 || r >= h as i32 || c >= w as i32 {
                            continue;
                        }
                        let (r, c) = (r as usize, c as usize);
                        if g.get(r, c) == b || cells.contains(&(r, c)) {
                            o.set(r, c, v);
                        }
                    }
                }
                Some(o)
            }
            Local(_) | Lib { .. } => unreachable!(),
            Recolor(k, key, t) => {
                let mut o = g.clone();
                for inf in obj_infos(g, bg(g), k) {
                    let col = t[obj_key(key, &inf)];
                    if col == 255 {
                        return None; // key never seen in training
                    }
                    inf.cells.iter().for_each(|&(r, c)| o.set(r, c, col));
                }
                Some(o)
            }
        }
    }
}

// ---------- grid helpers ----------

/// Background rule switch. Default (false): 0 when present (the ARC convention),
/// else the most common color. True: always the most common color. On training
/// folds 0-2 the default solved 76 vs 70 tasks.
pub static BG_MOST_COMMON: AtomicBool = AtomicBool::new(false);

/// Per-grid background: 0 if present, else the most common color (ties go to
/// the lower color).
pub fn bg(g: &Grid) -> u8 {
    if !BG_MOST_COMMON.load(AtOrd::Relaxed) && g.c.contains(&0) {
        return 0;
    }
    let mut n = [0usize; 10];
    g.c.iter().for_each(|&v| n[v as usize] += 1);
    (0..10u8).max_by_key(|&i| (n[i as usize], std::cmp::Reverse(i))).unwrap()
}

fn build(h: usize, w: usize, f: impl Fn(usize, usize) -> u8) -> Option<Grid> {
    if h == 0 || w == 0 || h > 30 || w > 30 {
        return None;
    }
    let mut o = Grid::new(h, w, 0);
    for r in 0..h {
        for c in 0..w {
            o.set(r, c, f(r, c));
        }
    }
    Some(o)
}

fn hcat(a: &Grid, b: &Grid) -> Option<Grid> {
    if a.h != b.h {
        return None;
    }
    build(a.h, a.w + b.w, |r, c| if c < a.w { a.get(r, c) } else { b.get(r, c - a.w) })
}

fn vcat(a: &Grid, b: &Grid) -> Option<Grid> {
    if a.w != b.w {
        return None;
    }
    build(a.h + b.h, a.w, |r, c| if r < a.h { a.get(r, c) } else { b.get(r - a.h, c) })
}

/// Run a "downward" transform in direction d (0 down, 1 up, 2 right, 3 left).
fn via_down(g: &Grid, d: u8, f: fn(&Grid) -> Grid) -> Option<Grid> {
    use Op::*;
    match d {
        0 => Some(f(g)),
        1 => FlipV.apply(&f(&FlipV.apply(g)?)),
        2 => Transpose.apply(&f(&Transpose.apply(g)?)),
        _ => Transpose.apply(&FlipV.apply(&f(&FlipV.apply(&Transpose.apply(g)?)?))?),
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
    build(r1 - r0 + 1, c1 - c0 + 1, |r, c| g.get(r + r0, c + c0))
}

/// 3x3 neighborhood in row-major order; 10 marks off-grid cells.
fn patch(g: &Grid, r: usize, c: usize) -> [u8; 9] {
    let mut p = [10u8; 9];
    for (i, v) in p.iter_mut().enumerate() {
        let (rr, cc) = (r as i32 + i as i32 / 3 - 1, c as i32 + i as i32 % 3 - 1);
        if rr >= 0 && cc >= 0 && rr < g.h as i32 && cc < g.w as i32 {
            *v = g.get(rr as usize, cc as usize);
        }
    }
    p
}

/// Connected components of non-background cells, in scan order.
/// `diag`: 8-connected; `multi`: any non-background color joins.
pub fn objects(g: &Grid, bg: u8, diag: bool, multi: bool) -> Vec<Vec<(usize, usize)>> {
    let (h, w) = (g.h, g.w);
    let mut seen = vec![false; h * w];
    let mut out = Vec::new();
    for s in 0..h * w {
        if seen[s] || g.c[s] == bg {
            continue;
        }
        seen[s] = true;
        let (mut stack, mut comp) = (vec![s], Vec::new());
        while let Some(i) = stack.pop() {
            let (r, c) = ((i / w) as i32, (i % w) as i32);
            comp.push((r as usize, c as usize));
            for (dr, dc) in DIRS[8] {
                if !diag && dr * dc != 0 {
                    continue;
                }
                let (rr, cc) = (r + dr, c + dc);
                if rr < 0 || cc < 0 || rr >= h as i32 || cc >= w as i32 {
                    continue;
                }
                let j = rr as usize * w + cc as usize;
                if !seen[j] && g.c[j] != bg && (multi || g.c[j] == g.c[s]) {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        out.push(comp);
    }
    out
}

pub struct ObjInfo {
    pub cells: Vec<(usize, usize)>,
    bbox: Bbox,
    border: bool,
    holes: usize,
    ncolors: usize,
    rank_desc: usize,
    rank_asc: usize,
    shape_freq: usize,
    color_freq: usize,
    most_colors: bool,
    /// The bbox crop equals its left-right flip; how many objects are.
    sym: bool,
    sym_freq: usize,
}

/// Objects of a kind (bit 1: 8-connected, bit 2: multi-color) with the
/// per-object and relative properties criteria and recolor keys use.
pub fn obj_infos(g: &Grid, b: u8, kind: u8) -> Vec<ObjInfo> {
    let objs = if kind == 4 {
        // background regions: components of the background color
        let m = Grid { h: g.h, w: g.w, c: g.c.iter().map(|&v| (v == b) as u8).collect() };
        objects(&m, 0, false, false)
    } else {
        objects(g, b, kind & 1 != 0, kind & 2 != 0)
    };
    let mut shapes = Vec::new();
    let mut colors = Vec::new();
    let mut infos: Vec<ObjInfo> = objs
        .into_iter()
        .map(|cells| {
            let bb @ (r0, c0, r1, c1) = bbox(cells.iter().copied()).unwrap();
            let (bh, bw) = (r1 - r0 + 1, c1 - c0 + 1);
            let mut mask = vec![false; bh * bw];
            cells.iter().for_each(|&(r, c)| mask[(r - r0) * bw + c - c0] = true);
            // holes: cells inside the bbox, not in the object, unreachable from the bbox edge
            let mut reach = mask.clone();
            let mut stack: Vec<usize> =
                (0..bh * bw).filter(|&i| !mask[i] && (i / bw == 0 || i / bw == bh - 1 || i % bw == 0 || i % bw == bw - 1)).collect();
            stack.iter().for_each(|&i| reach[i] = true);
            while let Some(i) = stack.pop() {
                let (r, c) = (i / bw, i % bw);
                for j in [r.checked_sub(1).map(|r| r * bw + c), (r + 1 < bh).then(|| i + bw), c.checked_sub(1).map(|_| i - 1), (c + 1 < bw).then(|| i + 1)]
                    .into_iter()
                    .flatten()
                {
                    if !reach[j] {
                        reach[j] = true;
                        stack.push(j);
                    }
                }
            }
            let mut cnt = [0usize; 10];
            cells.iter().for_each(|&(r, c)| cnt[g.get(r, c) as usize] += 1);
            let main = (0..10).max_by_key(|&i| cnt[i]).unwrap();
            let sym = cells.iter().all(|&(r, c)| {
                let c2 = c1 - (c - c0);
                g.get(r, c2) == g.get(r, c) && cells.contains(&(r, c2))
            });
            let mut sh: Vec<(usize, usize)> = cells.iter().map(|&(r, c)| (r - r0, c - c0)).collect();
            sh.sort();
            shapes.push(sh);
            colors.push(main);
            ObjInfo {
                border: r0 == 0 || c0 == 0 || r1 + 1 == g.h || c1 + 1 == g.w,
                holes: reach.iter().filter(|&&x| !x).count(),
                ncolors: cnt.iter().filter(|&&n| n > 0).count(),
                bbox: bb,
                cells,
                rank_desc: 0,
                rank_asc: 0,
                shape_freq: 0,
                color_freq: 0,
                most_colors: false,
                sym,
                sym_freq: 0,
            }
        })
        .collect();
    let mut sizes: Vec<usize> = infos.iter().map(|o| o.cells.len()).collect();
    sizes.sort();
    sizes.dedup();
    let maxc = infos.iter().map(|o| o.ncolors).max().unwrap_or(0);
    let nsym = infos.iter().filter(|o| o.sym).count();
    for i in 0..infos.len() {
        let s = infos[i].cells.len();
        infos[i].rank_asc = sizes.iter().position(|&x| x == s).unwrap();
        infos[i].rank_desc = sizes.len() - 1 - infos[i].rank_asc;
        infos[i].shape_freq = shapes.iter().filter(|x| **x == shapes[i]).count();
        infos[i].color_freq = colors.iter().filter(|&&x| x == colors[i]).count();
        infos[i].most_colors = maxc > 1 && infos[i].ncolors == maxc;
        infos[i].sym_freq = nsym;
    }
    infos
}

/// Object criteria: 0 largest, 1 smallest, 2 unique color, 3 unique shape,
/// 4 most colors, 5 single pixel, 6 touches border, 7 has a hole, 8 the only
/// left-right symmetric object.
fn crit(cr: u8, o: &ObjInfo) -> bool {
    match cr {
        0 => o.rank_desc == 0,
        1 => o.rank_asc == 0,
        2 => o.color_freq == 1,
        3 => o.shape_freq == 1,
        4 => o.most_colors,
        5 => o.cells.len() == 1,
        6 => o.border,
        7 => o.holes > 0,
        _ => o.sym && o.sym_freq == 1,
    }
}

/// Recolor keys: 0 size, 1 size rank from largest, 2 from smallest, 3 touches
/// border, 4 hole cells, 5 bbox height, 6 bbox width, 7 count of same shape,
/// 8 is largest, 9 is smallest, 10 is a single pixel, 11 has a hole, 12 size
/// extreme (0 neither, 1 largest, 2 smallest, 3 both).
fn obj_key(key: u8, o: &ObjInfo) -> usize {
    let (r0, c0, r1, c1) = o.bbox;
    let v = match key {
        0 => o.cells.len(),
        1 => o.rank_desc,
        2 => o.rank_asc,
        3 => o.border as usize,
        4 => o.holes,
        5 => r1 - r0 + 1,
        6 => c1 - c0 + 1,
        7 => o.shape_freq,
        8 => (o.rank_desc == 0) as usize,
        9 => (o.rank_asc == 0) as usize,
        10 => (o.cells.len() == 1) as usize,
        11 => (o.holes > 0) as usize,
        _ => (o.rank_desc == 0) as usize + 2 * (o.rank_asc == 0) as usize,
    };
    v.min(15)
}

/// Non-background cells in each column slide to the bottom, keeping their order.
fn gravity_down(g: &Grid) -> Grid {
    let b = bg(g);
    let mut o = Grid::new(g.h, g.w, b);
    for c in 0..g.w {
        let mut r_out = g.h;
        for r in (0..g.h).rev() {
            if g.get(r, c) != b {
                r_out -= 1;
                o.set(r_out, c, g.get(r, c));
            }
        }
    }
    o
}

/// Each 8-connected multi-color object falls rigidly; lowest objects move first.
fn obj_gravity_down(g: &Grid) -> Grid {
    let b = bg(g);
    let mut objs = objects(g, b, true, true);
    objs.sort_by_key(|o| std::cmp::Reverse(o.iter().map(|x| x.0).max()));
    let mut out = g.clone();
    for o in &objs {
        o.iter().for_each(|&(r, c)| out.set(r, c, b));
        let mut s = 0;
        while o.iter().all(|&(r, c)| r + s + 1 < g.h && out.get(r + s + 1, c) == b) {
            s += 1;
        }
        o.iter().for_each(|&(r, c)| out.set(r + s, c, g.get(r, c)));
    }
    out
}

/// Fill cells of color m from the best-supported mirror (H, V), rotation (180)
/// and diagonal symmetries, each with a free axis position. A symmetry is used
/// only if it has no conflict among known cells and covers half of them.
fn sym_fill(g: &Grid, m: u8) -> Option<Grid> {
    if !g.c.contains(&m) {
        return None;
    }
    let (h, w) = (g.h as i32, g.w as i32);
    let map = |f: u8, a: i32, b: i32, r: i32, c: i32| match f {
        0 => (r, a - c),
        1 => (a - r, c),
        2 => (a - r, b - c),
        3 => (c + a, r - a),
        _ => (a - c, a - r),
    };
    let inb = |r: i32, c: i32| r >= 0 && c >= 0 && r < h && c < w;
    let at = |r: i32, c: i32| g.c[(r * w + c) as usize];
    let n_known = g.c.iter().filter(|&&v| v != m).count() as i32;
    let mut syms = Vec::new();
    for f in 0..5u8 {
        let params: Vec<(i32, i32)> = match f {
            0 => (0..=2 * w - 2).map(|a| (a, 0)).collect(),
            1 => (0..=2 * h - 2).map(|a| (a, 0)).collect(),
            2 => ((h - 4).max(0)..=h + 2).flat_map(|a| ((w - 4).max(0)..=w + 2).map(move |b| (a, b))).collect(),
            3 => (-(h - 1)..=w - 1).map(|a| (a, 0)).collect(),
            _ => (0..=h + w - 2).map(|a| (a, 0)).collect(),
        };
        let mut best = (0, None);
        for (a, b) in params {
            let mut agree = 0;
            let ok = (0..h).all(|r| {
                (0..w).all(|c| {
                    let (r2, c2) = map(f, a, b, r, c);
                    if at(r, c) == m || (r2, c2) == (r, c) || !inb(r2, c2) || at(r2, c2) == m {
                        return true;
                    }
                    agree += 1;
                    at(r2, c2) == at(r, c)
                })
            });
            if ok && agree > best.0 {
                best = (agree, Some((a, b)));
            }
        }
        if let (n, Some((a, b))) = best {
            if 2 * n >= n_known {
                syms.push((f, a, b));
            }
        }
    }
    if syms.is_empty() {
        return None;
    }
    let mut o = g.clone();
    let mut known: Vec<bool> = g.c.iter().map(|&v| v != m).collect();
    loop {
        let mut changed = false;
        for r in 0..h {
            for c in 0..w {
                let i = (r * w + c) as usize;
                if known[i] {
                    continue;
                }
                for &(f, a, b) in &syms {
                    let (r2, c2) = map(f, a, b, r, c);
                    if inb(r2, c2) && known[(r2 * w + c2) as usize] {
                        o.c[i] = o.c[(r2 * w + c2) as usize];
                        known[i] = true;
                        changed = true;
                        break;
                    }
                }
            }
        }
        if !changed {
            return Some(o);
        }
    }
}

fn period_fill(g: &Grid, m: u8) -> Option<Grid> {
    if !g.c.contains(&m) {
        return None;
    }
    let (h, w) = (g.h, g.w);
    // Candidate lattices as class functions, smallest class count first.
    let mut cands: Vec<(usize, usize, usize)> = Vec::new(); // (classes, kind/ph, pw or p)
    for ph in 1..=h {
        for pw in 1..=w {
            if (ph, pw) != (h, w) {
                cands.push((ph * pw, ph, pw));
            }
        }
    }
    for p in 2..=h.max(w) {
        cands.push((p, 0, p)); // diagonal: class (r + c) % p
    }
    cands.sort();
    for (n, ph, pw) in cands {
        let class = |i: usize| if ph == 0 { (i / w + i % w) % pw } else { (i / w % ph) * pw + i % w % pw };
        let mut val = vec![255u8; n];
        let mut ok = true;
        for i in (0..h * w).filter(|&i| g.c[i] != m) {
            let k = class(i);
            if val[k] == 255 {
                val[k] = g.c[i];
            } else if val[k] != g.c[i] {
                ok = false;
                break;
            }
        }
        if ok && val.iter().all(|&v| v != 255) {
            let mut o = g.clone();
            (0..h * w).for_each(|i| o.c[i] = val[class(i)]);
            return Some(o);
        }
    }
    None
}

/// Rows from the first to the last non-background row repeat with their smallest
/// period, in both directions, over the whole height.
fn period_tile_rows(g: &Grid) -> Option<Grid> {
    let b = bg(g);
    let r0 = (0..g.h).find(|&r| (0..g.w).any(|c| g.get(r, c) != b))?;
    let r1 = (0..g.h).rev().find(|&r| (0..g.w).any(|c| g.get(r, c) != b))?;
    let same = |a: usize, x: usize| (0..g.w).all(|c| g.get(a, c) == g.get(x, c));
    let p = (1..=r1 - r0 + 1).find(|&p| (r0..=r1).filter(|&r| r + p <= r1).all(|r| same(r, r + p)))?;
    build(g.h, g.w, |r, c| g.get(r0 + (r as i64 - r0 as i64).rem_euclid(p as i64) as usize, c))
}

/// Learn a `Stamp` table; None on conflict, if nothing changes, or if the stamps
/// do not reproduce every train output.
pub fn learn_stamp(xs: &[Grid], ys: &[&Grid]) -> Option<Arc<[([u8; 3], [u8; 25])]>> {
    let mut m: std::collections::BTreeMap<[u8; 3], ([u8; 25], [bool; 25], usize)> = Default::default();
    let mut changed = false;
    for (x, y) in xs.iter().zip(ys) {
        let b = bg(x);
        for cells in objects(x, b, true, false) {
            let (r0, c0, r1, c1) = bbox(cells.iter().copied())?;
            if r1 - r0 > 2 || c1 - c0 > 2 {
                continue; // stamps only for objects up to 3x3
            }
            let key = [x.get(cells[0].0, cells[0].1), (r1 - r0 + 1) as u8, (c1 - c0 + 1) as u8];
            let (s, moved, n) = m.entry(key).or_insert(([255; 25], [false; 25], 0));
            *n += 1;
            for (i, e) in s.iter_mut().enumerate() {
                let (r, c) = (r0 as i32 - 1 + i as i32 / 5, c0 as i32 - 1 + i as i32 % 5);
                if r < 0 || c < 0 || r >= x.h as i32 || c >= x.w as i32 {
                    continue;
                }
                let (r, c) = (r as usize, c as usize);
                let own = cells.contains(&(r, c));
                if x.get(r, c) != b && !own {
                    continue;
                }
                let v = y.get(r, c);
                if *e != 255 && *e != v {
                    return None;
                }
                changed |= v != x.get(r, c);
                moved[i] |= v != x.get(r, c);
                *e = v;
            }
        }
    }
    // A stamp that changes something must be seen on 2+ objects (no memorized
    // one-offs); entries that never change their cell carry no information.
    if m.values().any(|(_, mv, n)| *n < 2 && mv.contains(&true)) {
        return None;
    }
    let t: Arc<[([u8; 3], [u8; 25])]> = m
        .into_iter()
        .filter(|(_, (_, mv, _))| mv.contains(&true))
        .map(|(k, (s, mv, _))| (k, std::array::from_fn(|i| if mv[i] { s[i] } else { 255 })))
        .collect();
    let op = Op::Stamp(t.clone());
    (changed && xs.iter().zip(ys).all(|(x, y)| op.apply(x).as_ref() == Some(*y))).then_some(t)
}

fn rays(g: &Grid, d: usize, stop: bool) -> Option<Grid> {
    let b = bg(g);
    let (h, w) = (g.h as i32, g.w as i32);
    let at = |r: i32, c: i32| g.c[(r * w + c) as usize];
    let inb = |r: i32, c: i32| r >= 0 && c >= 0 && r < h && c < w;
    let mut o = g.clone();
    let mut any = false;
    for r in 0..h {
        for c in 0..w {
            let v = at(r, c);
            if v == b || DIRS[8].iter().any(|(dr, dc)| inb(r + dr, c + dc) && at(r + dr, c + dc) != b) {
                continue; // sources are isolated pixels
            }
            any = true;
            for (dr, dc) in DIRS[d] {
                let (mut rr, mut cc) = (r + dr, c + dc);
                while inb(rr, cc) {
                    if at(rr, cc) != b {
                        if stop {
                            break;
                        }
                    } else {
                        o.c[(rr * w + cc) as usize] = v;
                    }
                    rr += dr;
                    cc += dc;
                }
            }
        }
    }
    any.then_some(o)
}

fn connect(g: &Grid, k: u8) -> Grid {
    let b = bg(g);
    let (h, w) = (g.h as i32, g.w as i32);
    let mut o = g.clone();
    // Line families as (start cells, step): rows, columns, diagonals, anti-diagonals.
    let fams: [(Vec<(i32, i32)>, (i32, i32)); 4] = [
        ((0..h).map(|r| (r, 0)).collect(), (0, 1)),
        ((0..w).map(|c| (0, c)).collect(), (1, 0)),
        ((0..h).map(|r| (r, 0)).chain((1..w).map(|c| (0, c))).collect(), (1, 1)),
        ((0..h).map(|r| (r, w - 1)).chain((0..w - 1).map(|c| (0, c))).collect(), (1, -1)),
    ];
    for (f, (starts, (dr, dc))) in fams.iter().enumerate() {
        let on = match k {
            2 => f < 2,
            5 => true,
            _ => k as usize == f || (k == 3 && f == 2) || (k == 4 && f == 3),
        };
        if !on {
            continue;
        }
        for &(r0, c0) in starts {
            let line: Vec<usize> = (0..)
                .map(|i| (r0 + i * dr, c0 + i * dc))
                .take_while(|&(r, c)| r >= 0 && c >= 0 && r < h && c < w)
                .map(|(r, c)| (r * w + c) as usize)
                .collect();
            let mut last: Option<(usize, u8)> = None;
            for (i, &cell) in line.iter().enumerate() {
                let v = g.c[cell];
                if v == b {
                    continue;
                }
                if let Some((li, lv)) = last {
                    if lv == v {
                        line[li + 1..i].iter().for_each(|&x| o.c[x] = v);
                    }
                }
                last = Some((i, v));
            }
        }
    }
    o
}

fn fill_enclosed(g: &Grid, col: u8) -> Option<Grid> {
    let b = bg(g);
    if col == b {
        return None;
    }
    let (h, w) = (g.h, g.w);
    let mut reach = vec![false; h * w];
    let mut stack: Vec<usize> =
        (0..h * w).filter(|&i| g.c[i] == b && (i / w == 0 || i / w == h - 1 || i % w == 0 || i % w == w - 1)).collect();
    stack.iter().for_each(|&i| reach[i] = true);
    while let Some(i) = stack.pop() {
        let (r, c) = (i / w, i % w);
        for j in [(r > 0).then(|| i - w), (r + 1 < h).then(|| i + w), (c > 0).then(|| i - 1), (c + 1 < w).then(|| i + 1)].into_iter().flatten() {
            if !reach[j] && g.c[j] == b {
                reach[j] = true;
                stack.push(j);
            }
        }
    }
    let mut o = g.clone();
    (0..h * w).filter(|&i| g.c[i] == b && !reach[i]).for_each(|i| o.c[i] = col);
    Some(o)
}

/// Split into cells: 0 by full separator lines of one non-background color,
/// 1 left|right halves, 2 top/bottom halves (an odd middle line must be uniform),
/// 3 non-empty blocks between empty rows and columns.
fn split(g: &Grid, mode: u8) -> Option<Vec<Grid>> {
    let (h, w) = (g.h, g.w);
    let row_u = |r: usize| (0..w).all(|c| g.get(r, c) == g.get(r, 0));
    let col_u = |c: usize| (0..h).all(|r| g.get(r, c) == g.get(0, c));
    let segs = |n: usize, seps: &[usize]| -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        let mut s = 0;
        for e in seps.iter().copied().chain([n]) {
            if e > s {
                v.push((s, e - 1));
            }
            s = e + 1;
        }
        v
    };
    let (rs, cs) = match mode {
        0 => {
            let b = bg(g);
            let rows: Vec<usize> = (0..h).filter(|&r| row_u(r) && g.get(r, 0) != b).collect();
            let cols: Vec<usize> = (0..w).filter(|&c| col_u(c) && g.get(0, c) != b).collect();
            let mut cols_c = rows.iter().map(|&r| g.get(r, 0)).chain(cols.iter().map(|&c| g.get(0, c)));
            let s = cols_c.next()?;
            if !cols_c.all(|x| x == s) {
                return None;
            }
            (segs(h, &rows), segs(w, &cols))
        }
        1 if w % 2 == 0 => (vec![(0, h - 1)], vec![(0, w / 2 - 1), (w / 2, w - 1)]),
        1 if w > 1 && col_u(w / 2) => (vec![(0, h - 1)], vec![(0, w / 2 - 1), (w / 2 + 1, w - 1)]),
        2 if h % 2 == 0 => (vec![(0, h / 2 - 1), (h / 2, h - 1)], vec![(0, w - 1)]),
        2 if h > 1 && row_u(h / 2) => (vec![(0, h / 2 - 1), (h / 2 + 1, h - 1)], vec![(0, w - 1)]),
        3 => {
            // blocks separated by empty (all-background) rows and columns
            let b = bg(g);
            let rows: Vec<usize> = (0..h).filter(|&r| (0..w).all(|c| g.get(r, c) == b)).collect();
            let cols: Vec<usize> = (0..w).filter(|&c| (0..h).all(|r| g.get(r, c) == b)).collect();
            (segs(h, &rows), segs(w, &cols))
        }
        _ => return None,
    };
    let b = bg(g);
    let cells: Vec<Grid> = rs
        .iter()
        .flat_map(|&(r0, r1)| cs.iter().map(move |&(c0, c1)| (r0, c0, r1, c1)))
        .filter_map(|bb| crop(g, bb))
        .filter(|x| mode != 3 || x.c.iter().any(|&v| v != b))
        .collect();
    (cells.len() >= 2).then_some(cells)
}

/// Pick: 0 most non-background, 1 least, 2 the unique pattern, 3 most colors,
/// 4 fewest colors, 5 first, 6 last, 7 the unique color set. The winner must be unique.
fn split_pick(g: &Grid, s: u8, p: u8) -> Option<Grid> {
    let b = bg(g);
    let cells = split(g, s)?;
    let ncol = |x: &Grid| (0..10u8).filter(|v| *v != b && x.c.contains(v)).count() as i64;
    let score = |x: &Grid| -> i64 {
        match p {
            0 => x.c.iter().filter(|&&v| v != b).count() as i64,
            1 => -(x.c.iter().filter(|&&v| v != b).count() as i64),
            2 => -(cells.iter().filter(|y| *y == x).count() as i64),
            3 => ncol(x),
            4 => -ncol(x),
            7 => {
                let set = |y: &Grid| (0..10u8).filter(|v| *v != b && y.c.contains(v)).fold(0u16, |m, v| m | 1 << v);
                -(cells.iter().filter(|y| set(y) == set(x)).count() as i64)
            }
            _ => 0,
        }
    };
    if p >= 5 {
        return Some(if p == 5 { cells[0].clone() } else { cells[cells.len() - 1].clone() });
    }
    let scores: Vec<i64> = cells.iter().map(score).collect();
    let best = *scores.iter().max()?;
    let mut it = (0..cells.len()).filter(|&i| scores[i] == best);
    match (it.next(), it.next()) {
        (Some(i), None) => Some(cells[i].clone()),
        _ => None,
    }
}

fn overlay(g: &Grid, s: u8, l: u8) -> Option<Grid> {
    let b = bg(g);
    let cells = split(g, s)?;
    let (h, w) = (cells[0].h, cells[0].w);
    if cells.iter().any(|x| (x.h, x.w) != (h, w)) {
        return None;
    }
    build(h, w, |r, c| {
        let on: Vec<bool> = cells.iter().map(|x| x.get(r, c) != b).collect();
        let n = on.iter().filter(|&&x| x).count();
        let m = |t: bool| t as u8;
        match l {
            0 => m(n == on.len()),
            1 => m(n > 0),
            2 => m(n == 1),
            3 => m(n == 0),
            4 => m(on[0] && n == 1),
            5 => cells.iter().map(|x| x.get(r, c)).find(|&v| v != b).unwrap_or(b),
            _ => cells.iter().rev().map(|x| x.get(r, c)).find(|&v| v != b).unwrap_or(b),
        }
    })
}

// ---------- programs and priors ----------

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub ops: Vec<Op>,
    /// Learned global color remap, applied last. Unseen colors map to themselves.
    pub cmap: Option<[u8; 10]>,
}

impl Program {
    /// Token sequence the prior scores: START, op families, [color_map], END.
    pub fn tokens(&self) -> Vec<usize> {
        let mut t = vec![START];
        t.extend(self.ops.iter().map(|o| o.family()));
        if self.cmap.is_some() {
            t.push(COLOR_MAP);
        }
        t.push(END);
        t
    }

    /// Bits for everything except the family names: op parameters and remap entries.
    pub fn param_bits(&self) -> f64 {
        let ops: f64 = self.ops.iter().map(|o| o.param_bits()).sum();
        let cmap = self.cmap.map_or(0.0, |m| {
            let changed = (0..10).filter(|&i| m[i] != i as u8).count() as f64;
            // count of changed entries + (source, target) per entry
            11f64.log2() + changed * (10f64.log2() + 9f64.log2())
        });
        ops + cmap
    }

    /// Description length under the uniform prior (every family and END equally likely).
    pub fn bits(&self) -> f64 {
        (self.tokens().len() - 1) as f64 * ((NF + 1) as f64).log2() + self.param_bits()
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
        let mut f: Vec<usize> = self.tokens().into_iter().filter(|&t| t < NF).collect();
        f.sort();
        f.dedup();
        f
    }

    pub fn describe(&self) -> String {
        let mut s: Vec<String> = self.ops.iter().map(describe_op).collect();
        if self.cmap.is_some() {
            s.push("ColorMap".into());
        }
        if s.is_empty() { "Identity".into() } else { s.join(" > ") }
    }
}

/// Readable form of one op; a library op shows its body.
pub fn describe_op(o: &Op) -> String {
    match o {
        Op::Recolor(k, key, _) => format!("Recolor({k}, {key})"),
        Op::Local(t) => format!("Local({} entries)", t.len()),
        Op::Stamp(t) => format!("Stamp({} keys)", t.len()),
        Op::Lib { id, body, .. } => format!("L{id}[{}]", body.iter().map(describe_op).collect::<Vec<_>>().join(" > ")),
        _ => format!("{o:?}"),
    }
}

/// Bits for each token given the previous one: `lp[prev][next]`, prev in
/// 0..=START, next in 0..=END. Uniform, or fitted from solved programs.
/// With a library, library entry j is token START + 1 + j (both as prev and
/// next); the START column is then a dead entry (infinite bits).
#[derive(Clone, Debug)]
pub struct Prior {
    pub lp: Vec<Vec<f64>>,
    /// Bits for each variant given its family: `var[family][variant]`.
    pub var: Vec<Vec<f64>>,
}

/// Number of variants per token (color_map has one; its entries are a table).
/// END and START have none; library entry j has `lib_vars[j]`.
fn variant_counts(lib_vars: &[usize]) -> Vec<usize> {
    let mut n = vec![1; NF];
    for o in all_ops().into_iter().chain([Op::Recolor(0, 0, [255; 16])]) {
        n[o.family()] = o.variant().1;
    }
    if !lib_vars.is_empty() {
        n.extend([0, 0]);
        n.extend(lib_vars);
    }
    n
}

impl Prior {
    pub fn uniform() -> Prior {
        Prior::uniform_lib(&[])
    }

    /// Uniform over families, END and `lib_vars.len()` library entries.
    pub fn uniform_lib(lib_vars: &[usize]) -> Prior {
        let (rows, ntok) = (START + 1 + lib_vars.len(), NF + 1 + lib_vars.len());
        let cols = if lib_vars.is_empty() { NF + 1 } else { rows };
        let row: Vec<f64> = (0..cols).map(|n| if n == START { f64::INFINITY } else { (ntok as f64).log2() }).collect();
        Prior { lp: vec![row; rows], var: variant_counts(lib_vars).into_iter().map(|n| vec![(n as f64).log2(); n]).collect() }
    }

    /// Bigram counts over token sequences, smoothed toward an add-one unigram:
    /// p(n | p) = (c(p, n) + alpha * p_uni(n)) / (c(p) + alpha). Variants within
    /// a family: p(v | f) = (c(v) + alpha / n_f) / (c(f) + alpha). Like keyframe
    /// firing probabilities: counts plus a pseudo-count floor.
    pub fn fit(progs: &[&Program], alpha: f64) -> Prior {
        Prior::fit_lib(progs, alpha, &[])
    }

    /// `fit` over a vocabulary extended by library entries (see `Prior`).
    pub fn fit_lib(progs: &[&Program], alpha: f64, lib_vars: &[usize]) -> Prior {
        let rows = START + 1 + lib_vars.len();
        let v = if lib_vars.is_empty() { NF + 1 } else { rows };
        let ntok = NF + 1 + lib_vars.len(); // every token but START can follow
        let mut uni = vec![0.0; v];
        let mut big = vec![vec![0.0; v]; rows];
        let mut cv: Vec<Vec<f64>> = variant_counts(lib_vars).into_iter().map(|n| vec![0.0; n]).collect();
        for p in progs {
            for t in p.tokens().windows(2) {
                uni[t[1]] += 1.0;
                big[t[0]][t[1]] += 1.0;
            }
            for o in &p.ops {
                cv[o.family()][o.variant().0] += 1.0;
            }
        }
        let tot: f64 = uni.iter().sum();
        let pu: Vec<f64> = (0..v).map(|n| if n == START { 0.0 } else { (uni[n] + 1.0) / (tot + ntok as f64) }).collect();
        let lp = big
            .iter()
            .map(|row| {
                let rs: f64 = row.iter().sum();
                (0..v).map(|n| -((row[n] + alpha * pu[n]) / (rs + alpha)).log2()).collect()
            })
            .collect();
        let var = cv
            .iter()
            .map(|row| {
                let (rs, n) = (row.iter().sum::<f64>(), row.len() as f64);
                row.iter().map(|&c| -((c + alpha / n) / (rs + alpha)).log2()).collect()
            })
            .collect();
        Prior { lp, var }
    }

    /// Bits of one op step after token `prev`: family, variant, tables.
    pub fn op_bits(&self, prev: usize, o: &Op) -> f64 {
        let f = o.family();
        self.lp[prev][f] + self.var[f][o.variant().0] + o.table_bits()
    }

    pub fn bits(&self, p: &Program) -> f64 {
        let t = p.tokens();
        let ops: f64 = p.ops.iter().enumerate().map(|(i, o)| self.op_bits(t[i], o)).sum();
        // remaining transitions: into color_map (if any) and END
        let tail: f64 = t[p.ops.len()..].windows(2).map(|w| self.lp[w[0]][w[1]]).sum();
        let cmap = Program { ops: vec![], cmap: p.cmap }.param_bits();
        ops + tail + cmap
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

/// Learn a 3x3-neighborhood -> color table; None on conflict or if nothing changes.
pub fn learn_local(xs: &[Grid], ys: &[&Grid]) -> Option<Arc<[([u8; 9], u8)]>> {
    let mut m = std::collections::BTreeMap::new();
    for (x, y) in xs.iter().zip(ys) {
        for i in 0..x.h * x.w {
            let k = patch(x, i / x.w, i % x.w);
            if *m.entry(k).or_insert(y.c[i]) != y.c[i] {
                return None;
            }
        }
    }
    m.iter().any(|(k, v)| k[4] != *v).then(|| m.into_iter().collect())
}

/// Learn a per-object recolor table: background cells must be unchanged and
/// each object must become one color, a function of its key.
pub fn learn_recolor(xs: &[Grid], ys: &[&Grid], kind: u8, key: u8) -> Option<[u8; 16]> {
    let mut t = [255u8; 16];
    for (x, y) in xs.iter().zip(ys) {
        let b = bg(x);
        for inf in obj_infos(x, b, kind) {
            let col = y.get(inf.cells[0].0, inf.cells[0].1);
            if inf.cells.iter().any(|&(r, c)| y.get(r, c) != col) {
                return None;
            }
            let k = obj_key(key, &inf);
            if t[k] != 255 && t[k] != col {
                return None;
            }
            t[k] = col;
        }
    }
    Some(t)
}

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub time: Duration,
    pub max_nodes: usize,
    /// Stop once this many consistent programs are recorded.
    pub max_found: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Budget { time: Duration::from_millis(1500), max_nodes: usize::MAX, max_found: 100 }
    }
}

pub struct SearchResult {
    /// Consistent programs in discovery order.
    pub found: Vec<Program>,
    /// Nodes searched when each `found` program was recorded.
    pub found_at: Vec<usize>,
    /// Chain states materialized.
    pub nodes: usize,
    /// (nodes, seconds) when the first consistent program appeared.
    pub first_hit: Option<(usize, f64)>,
    pub secs: f64,
}

/// Legacy entry point: uniform prior, default budget, no test inputs.
pub fn search(train: &[(Grid, Grid)], max_depth: usize) -> Vec<Program> {
    search_prior(train, &[], &Prior::uniform(), max_depth, &Budget::default()).found
}

/// Heap entry: (cost of the child, parent node, rank k among the parent's successors).
struct E(f64, usize, usize);
impl PartialEq for E {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for E {}
impl PartialOrd for E {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for E {
    // Reversed: BinaryHeap pops the cheapest; ties go to older parents, then lower k.
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1)).then(o.2.cmp(&self.2))
    }
}

struct Node {
    parent: usize,
    op: Option<Op>,
    depth: usize,
    cost: f64,
    /// Cached state for shallow nodes (root and depth 1); deeper ones are replayed.
    state: Option<Vec<Grid>>,
}

#[derive(Clone)]
enum Fin {
    Exact,
    Cmap([u8; 10]),
    Learned(Op),
}

fn finishers(cur: &[Grid], ys: &[&Grid], ntr: usize) -> Vec<Fin> {
    let xs = &cur[..ntr];
    if xs.iter().zip(ys).all(|(a, b)| a == *b) {
        return vec![Fin::Exact];
    }
    if xs.iter().zip(ys).any(|(a, b)| (a.h, a.w) != (b.h, b.w)) {
        return vec![];
    }
    let mut out = Vec::new();
    if let Some(m) = learn_cmap(xs, ys) {
        out.push(Fin::Cmap(m));
    }
    // Object recolor needs background cells untouched; region recolor (kind 4)
    // needs the rest untouched.
    let untouched = |want_bg: bool| {
        xs.iter().zip(ys).all(|(x, y)| {
            let b = bg(x);
            x.c.iter().zip(&y.c).all(|(&a, &v)| (a == b) != want_bg || a == v)
        })
    };
    let kinds: Vec<u8> = [(untouched(true), 0..4u8), (untouched(false), 4..5u8)].into_iter().filter(|x| x.0).flat_map(|x| x.1).collect();
    if !kinds.is_empty() {
        for k in kinds {
            for key in 0..NKEY {
                if let Some(t) = learn_recolor(xs, ys, k, key) {
                    let op = Op::Recolor(k, key, t);
                    if cur[ntr..].iter().all(|g| op.apply(g).is_some()) {
                        out.push(Fin::Learned(op));
                    }
                }
            }
        }
    }
    if let Some(t) = learn_stamp(xs, ys) {
        out.push(Fin::Learned(Op::Stamp(t)));
    }
    if let Some(t) = learn_local(xs, ys) {
        out.push(Fin::Learned(Op::Local(t)));
    }
    out
}

fn hash_state(s: &[Grid]) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// Best-first search in order of prior bits. Programs must reproduce every
/// train pair and run on every test input. Same-size tasks only try chains
/// that keep each grid's size (typed pruning by output size).
pub fn search_prior(train: &[(Grid, Grid)], tests: &[Grid], prior: &Prior, max_depth: usize, budget: &Budget) -> SearchResult {
    search_ops(train, tests, prior, &all_ops(), max_depth, budget)
}

/// `search_prior` over a given op set, e.g. `all_ops()` plus library instances.
/// The prior must cover every op's token.
pub fn search_ops(train: &[(Grid, Grid)], tests: &[Grid], prior: &Prior, ops: &[Op], max_depth: usize, budget: &Budget) -> SearchResult {
    let t0 = Instant::now();
    let ntr = train.len();
    let ys: Vec<&Grid> = train.iter().map(|p| &p.1).collect();
    let root: Vec<Grid> = train.iter().map(|p| p.0.clone()).chain(tests.iter().cloned()).collect();
    let same = train.iter().all(|(i, o)| (i.h, i.w) == (o.h, o.w));
    // Successors sorted by step bits, per previous token (family, START or library).
    let succ: Vec<Vec<(f64, Op)>> = (0..prior.lp.len())
        .map(|p| {
            let mut v: Vec<(f64, Op)> = ops.iter().map(|o| (prior.op_bits(p, o), o.clone())).collect();
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            v
        })
        .collect();
    let prev_tok = |n: &Node| n.op.as_ref().map_or(START, |o| o.family());

    let mut res = SearchResult { found: Vec::new(), found_at: Vec::new(), nodes: 0, first_hit: None, secs: 0.0 };
    let mut nodes = vec![Node { parent: 0, op: None, depth: 0, cost: 0.0, state: Some(root.clone()) }];
    let mut visited = HashSet::from([hash_state(&root)]);
    let mut fincache: HashMap<u64, Vec<Fin>> = HashMap::new();
    let mut heap = BinaryHeap::new();

    let record = |res: &mut SearchResult, chain: Vec<Op>, fins: &[Fin], t0: &Instant| {
        for f in fins {
            if res.found.len() >= budget.max_found {
                return;
            }
            let mut ops = chain.clone();
            let cmap = match f {
                Fin::Exact => None,
                Fin::Cmap(m) => Some(*m),
                Fin::Learned(op) => {
                    ops.push(op.clone());
                    None
                }
            };
            res.found.push(Program { ops, cmap });
            res.found_at.push(res.nodes);
            if res.first_hit.is_none() {
                res.first_hit = Some((res.nodes, t0.elapsed().as_secs_f64()));
            }
        }
    };
    let chain_of = |nodes: &[Node], mut id: usize| {
        let mut v = Vec::new();
        while let Some(op) = &nodes[id].op {
            v.push(op.clone());
            id = nodes[id].parent;
        }
        v.reverse();
        v
    };

    let f0 = finishers(&root, &ys, ntr);
    record(&mut res, vec![], &f0, &t0);
    if max_depth > 0 {
        heap.push(E(succ[START][0].0, 0, 0));
    }
    while let Some(E(cost, pid, k)) = heap.pop() {
        if t0.elapsed() > budget.time || res.nodes >= budget.max_nodes || res.found.len() >= budget.max_found {
            break;
        }
        let list = &succ[prev_tok(&nodes[pid])];
        if k + 1 < list.len() {
            heap.push(E(nodes[pid].cost + list[k + 1].0, pid, k + 1));
        }
        let op = list[k].1.clone();
        res.nodes += 1;
        // Parent state: cached, or replayed from its cached ancestor.
        let pstate = {
            let mut chain = Vec::new();
            let mut id = pid;
            while nodes[id].state.is_none() {
                chain.push(nodes[id].op.clone().unwrap());
                id = nodes[id].parent;
            }
            let mut s = nodes[id].state.clone().unwrap();
            for o in chain.iter().rev() {
                s = s.iter().map(|g| o.apply(g)).collect::<Option<Vec<_>>>().unwrap();
            }
            s
        };
        let Some(child) = pstate.iter().map(|g| op.apply(g)).collect::<Option<Vec<_>>>() else { continue };
        if child == pstate || (same && child.iter().zip(&root).any(|(a, b)| (a.h, a.w) != (b.h, b.w))) {
            continue;
        }
        let h = hash_state(&child);
        let mut chain = chain_of(&nodes, pid);
        chain.push(op.clone());
        if !visited.insert(h) {
            // Same outputs as an earlier chain: an alternative program, never expanded.
            if let Some(f) = fincache.get(&h) {
                record(&mut res, chain, &f.clone(), &t0);
            }
            continue;
        }
        let fins = finishers(&child, &ys, ntr);
        if !fins.is_empty() {
            record(&mut res, chain, &fins, &t0);
            fincache.insert(h, fins);
        }
        let depth = nodes[pid].depth + 1;
        if depth < max_depth {
            let id = nodes.len();
            let tok = op.family();
            heap.push(E(cost + succ[tok][0].0, id, 0));
            nodes.push(Node { parent: pid, op: Some(op), depth, cost, state: (depth + 2 <= max_depth).then_some(child) });
        }
    }
    res.secs = t0.elapsed().as_secs_f64();
    res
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
    prior_order(found, &Prior::uniform())
}

/// Programs sorted by bits under a prior; stable, so ties keep discovery order.
pub fn prior_order<'a>(found: &'a [Program], prior: &Prior) -> Vec<&'a Program> {
    let mut v: Vec<(f64, &Program)> = found.iter().map(|p| (prior.bits(p), p)).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v.into_iter().map(|x| x.1).collect()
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

    #[test]
    fn background_inferred() {
        let a = g(&[&[7, 7, 7, 7], &[7, 3, 3, 7], &[7, 7, 7, 1]]);
        assert_eq!(bg(&a), 7);
        assert_eq!(bg(&g(&[&[2, 0], &[0, 2]])), 0); // tie goes to the lower color
        assert_eq!(CropBbox.apply(&a).unwrap(), g(&[&[3, 3, 7], &[7, 7, 1]]));
        assert_eq!(Gravity(0).apply(&a).unwrap(), g(&[&[7, 7, 7, 7], &[7, 7, 7, 7], &[7, 3, 3, 1]]));
    }

    #[test]
    fn object_kinds_and_criteria() {
        // A diagonal pair is one object only when 8-connected; 1+2 is one multi-color object.
        let a = g(&[&[1, 0, 0, 0], &[0, 1, 0, 0], &[0, 0, 0, 0], &[0, 0, 1, 2]]);
        assert_eq!(objects(&a, 0, false, false).len(), 4);
        assert_eq!(objects(&a, 0, true, false).len(), 3);
        assert_eq!(objects(&a, 0, true, true).len(), 2);
        // Kind 3 (8-conn multi): select the multi-color object, remove single pixels.
        assert_eq!(Select(3, 4).apply(&a).unwrap(), g(&[&[1, 2]]));
        assert_eq!(Remove(0, 5).apply(&a).unwrap(), Grid::new(4, 4, 0));
        assert_eq!(Keep(1, 0).apply(&a).unwrap(), g(&[&[1, 0, 0, 0], &[0, 1, 0, 0], &[0, 0, 0, 0], &[0, 0, 0, 0]]));
    }

    #[test]
    fn symmetry_fill_and_crop() {
        let full = g(&[&[1, 2, 2, 1], &[3, 4, 4, 3], &[3, 4, 4, 3], &[1, 2, 2, 1]]);
        let masked = g(&[&[1, 2, 2, 1], &[3, 4, 9, 9], &[3, 4, 9, 9], &[1, 2, 2, 1]]);
        assert_eq!(SymFill(9).apply(&masked).unwrap(), full);
        assert_eq!(SymCrop(9).apply(&masked).unwrap(), g(&[&[4, 3], &[4, 3]]));
    }

    #[test]
    fn period_fill_and_crop() {
        let full = g(&[&[1, 2, 3, 1, 2, 3], &[4, 5, 6, 4, 5, 6]]);
        let masked = g(&[&[1, 2, 3, 1, 0, 0], &[4, 0, 6, 4, 5, 6]]);
        assert_eq!(PeriodFill(0).apply(&masked).unwrap(), full);
        assert_eq!(Period.apply(&full).unwrap(), g(&[&[1, 2, 3], &[4, 5, 6]]));
        assert_eq!(Shift(0).apply(&g(&[&[1, 1], &[0, 0]])).unwrap(), g(&[&[0, 0], &[1, 1]]));
    }

    #[test]
    fn rays_fill_connect() {
        let a = g(&[&[0, 0, 0], &[0, 4, 0], &[0, 0, 0]]);
        assert_eq!(Rays(4, true).apply(&a).unwrap(), g(&[&[0, 0, 0], &[4, 4, 4], &[0, 0, 0]]));
        let wall = g(&[&[3, 0, 0, 5], &[0, 0, 0, 5]]);
        assert_eq!(Rays(2, true).apply(&wall).unwrap(), g(&[&[3, 3, 3, 5], &[0, 0, 0, 5]]));
        let ring = g(&[&[1, 1, 1, 0], &[1, 0, 1, 0], &[1, 1, 1, 0], &[0, 0, 0, 0]]);
        assert_eq!(FillEnclosed(2).apply(&ring).unwrap().get(1, 1), 2);
        assert_eq!(Connect(0).apply(&g(&[&[6, 0, 0, 6]])).unwrap(), g(&[&[6, 6, 6, 6]]));
        assert_eq!(Connect(3).apply(&g(&[&[6, 0], &[0, 6]])).unwrap(), g(&[&[6, 0], &[0, 6]])); // already adjacent
        assert_eq!(Halo(2, false).apply(&a).unwrap(), g(&[&[0, 2, 0], &[2, 4, 2], &[0, 2, 0]]));
    }

    #[test]
    fn split_overlay_mirror() {
        // Two 3x2 halves split by a column of 5s.
        let a = g(&[&[1, 0, 5, 1, 1], &[0, 0, 5, 0, 1], &[0, 0, 5, 0, 0]]);
        assert_eq!(Overlay(0, 0).apply(&a).unwrap(), g(&[&[1, 0], &[0, 0], &[0, 0]])); // AND
        assert_eq!(Overlay(1, 1).apply(&a).unwrap(), g(&[&[1, 1], &[0, 1], &[0, 0]])); // OR, odd middle skipped
        assert_eq!(Overlay(0, 2).apply(&a).unwrap(), g(&[&[0, 1], &[0, 1], &[0, 0]])); // XOR
        assert_eq!(SplitPick(0, 0).apply(&a).unwrap(), g(&[&[1, 1], &[0, 1], &[0, 0]]));
        assert_eq!(Mirror(0).apply(&g(&[&[1, 2]])).unwrap(), g(&[&[1, 2, 2, 1]]));
        assert_eq!(Kron(false).apply(&g(&[&[1, 0], &[0, 0]])).unwrap().get(0, 0), 1);
    }

    #[test]
    fn recolor_by_size_rank() {
        let x = g(&[&[1, 1, 0, 1], &[1, 0, 0, 0], &[0, 0, 1, 1]]);
        let y = g(&[&[2, 2, 0, 4], &[2, 0, 0, 0], &[0, 0, 3, 3]]);
        let t = learn_recolor(&[x.clone()], &[&y], 0, 1).unwrap();
        assert_eq!(Recolor(0, 1, t).apply(&x).unwrap(), y);
        // Local 3x3 rule: learned from the same pair it reproduces it; unseen neighborhoods keep their color.
        let t = learn_local(&[x.clone()], &[&y]).unwrap();
        assert_eq!(Local(t.clone()).apply(&x).unwrap(), y);
        assert_eq!(Local(t).apply(&Grid::new(2, 2, 5)).unwrap(), Grid::new(2, 2, 5));
        let found = search(&[(x.clone(), y.clone())], 1);
        assert!(found.iter().any(|p| matches!(p.ops.last(), Some(Recolor(..)))));
    }

    #[test]
    fn learned_prior_prefers_frequent_composition() {
        let freq = Program { ops: vec![Rot90, FlipH], cmap: None };
        let rare = Program { ops: vec![Rot270, FlipV], cmap: None };
        assert_eq!(freq.bits(), rare.bits()); // equally long under uniform MDL
        let other = Program { ops: vec![Gravity(0)], cmap: None };
        let mut seen = vec![&freq; 5];
        seen.push(&other);
        let prior = Prior::fit(&seen, 2.0);
        assert!(prior.bits(&freq) < prior.bits(&rare));
        let pool = vec![rare.clone(), freq.clone()];
        assert_eq!(mdl_order(&pool)[0], &rare); // uniform tie: discovery order
        assert_eq!(prior_order(&pool, &prior)[0], &freq);
        // Uniform prior reproduces uniform MDL; variants are learned too.
        assert!((Prior::uniform().bits(&rare) - rare.bits()).abs() < 1e-9);
        let (sel_a, sel_b) = (Program { ops: vec![Select(0, 0)], cmap: None }, Program { ops: vec![Select(0, 1)], cmap: None });
        let p2 = Prior::fit(&[&sel_a, &sel_a, &sel_a], 2.0);
        assert_eq!(sel_a.bits(), sel_b.bits());
        assert!(p2.bits(&sel_a) < p2.bits(&sel_b));
        // Probabilities out of each context sum to 1.
        for row in &prior.lp {
            let s: f64 = row.iter().map(|b| 2f64.powf(-b)).sum();
            assert!((s - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn v5_scale_crop_dedup() {
        // two colors -> x2; one color is rejected (identity)
        assert_eq!(UpscaleN.apply(&g(&[&[1, 0], &[0, 2]])).unwrap(), Upscale(2).apply(&g(&[&[1, 0], &[0, 2]])).unwrap());
        assert!(UpscaleN.apply(&g(&[&[1, 0]])).is_none());
        assert_eq!(Dedup.apply(&g(&[&[1, 1, 2], &[1, 1, 2], &[3, 3, 4]])).unwrap(), g(&[&[1, 2], &[3, 4]]));
        let a = g(&[&[1, 2, 3], &[4, 5, 6], &[7, 8, 9]]);
        assert_eq!(CropCorner(0, 2, 2).apply(&a).unwrap(), g(&[&[1, 2], &[4, 5]]));
        assert_eq!(CropCorner(3, 1, 2).apply(&a).unwrap(), g(&[&[8, 9]]));
        assert!(CropCorner(0, 4, 1).apply(&a).is_none());
        // 46442a0e-style rotation quad
        assert_eq!(Mirror(5).apply(&g(&[&[8, 6], &[6, 8]])).unwrap(), g(&[&[8, 6, 6, 8], &[6, 8, 8, 6], &[6, 8, 8, 6], &[8, 6, 6, 8]]));
    }

    #[test]
    fn v5_fill_ops() {
        let a = g(&[&[1, 0, 0, 0], &[0, 0, 1, 0], &[0, 0, 0, 0]]);
        // 8-connected object 1/1 spans rows 0-1, cols 0-2
        assert_eq!(BboxFill(4).apply(&g(&[&[1, 0, 0], &[0, 1, 0]])).unwrap(), g(&[&[1, 4, 0], &[4, 1, 0]]));
        assert_eq!(FillLines(2).apply(&a).unwrap(), g(&[&[1, 2, 0, 2], &[0, 2, 1, 2], &[2, 2, 2, 2]]));
        assert_eq!(Swap.apply(&g(&[&[2, 4], &[4, 4]])).unwrap(), g(&[&[4, 2], &[2, 2]]));
        assert!(Swap.apply(&g(&[&[0, 1, 2, 3]])).is_none());
        assert_eq!(SymOr(1).apply(&g(&[&[0, 0], &[0, 0], &[3, 0]])).unwrap(), g(&[&[3, 0], &[0, 0], &[3, 0]]));
        assert_eq!(SymOr(0).apply(&g(&[&[5, 0, 0]])).unwrap(), g(&[&[5, 0, 5]]));
        // period 3 in columns, continued right (d8c310e9-style); period 2 rows both ways
        assert_eq!(PeriodTile(1).apply(&g(&[&[1, 2, 2, 1, 2, 2, 1, 0, 0]])).unwrap(), g(&[&[1, 2, 2, 1, 2, 2, 1, 2, 2]]));
        let band = g(&[&[0, 0], &[0, 0], &[1, 0], &[0, 1], &[0, 0]]);
        assert_eq!(PeriodTile(0).apply(&band).unwrap(), g(&[&[1, 0], &[0, 1], &[1, 0], &[0, 1], &[1, 0]]));
    }

    #[test]
    fn v5_counts_keys_stamp() {
        let a = g(&[&[3, 3, 3, 0], &[1, 0, 2, 2], &[0, 0, 0, 3]]);
        assert_eq!(ColorCount(0).apply(&a).unwrap(), g(&[&[3], &[2], &[1]]));
        assert_eq!(ColorCount(3).apply(&a).unwrap(), g(&[&[2, 1]]));
        assert!(ColorCount(0).apply(&g(&[&[0, 1, 2]])).is_none()); // tie
        // criterion 8: the only left-right symmetric object
        let s = g(&[&[1, 1, 0, 0], &[0, 0, 0, 2], &[0, 0, 2, 2]]);
        assert_eq!(Select(0, 8).apply(&s).unwrap(), g(&[&[1, 1]]));
        // key 12 recolors largest and smallest regions apart from the rest
        let x = g(&[&[1, 1, 1, 0, 1, 0, 1, 1], &[1, 1, 1, 0, 0, 0, 0, 0]]);
        let y = g(&[&[5, 5, 5, 0, 7, 0, 3, 3], &[5, 5, 5, 0, 0, 0, 0, 0]]);
        let t = learn_recolor(&[x.clone()], &[&y], 0, 12).unwrap();
        assert_eq!(Recolor(0, 12, t).apply(&x).unwrap(), y);
        // stamp: a 2 gets a diagonal 4 cross, 1 a + of 7 (0ca9ddb6); learned once, applied elsewhere
        let mut x = Grid::new(7, 7, 0);
        x.set(1, 1, 2);
        x.set(5, 5, 1);
        let mut y = x.clone();
        [(0, 0), (0, 2), (2, 0), (2, 2)].iter().for_each(|&(r, c)| y.set(r, c, 4));
        [(4, 5), (6, 5), (5, 4), (5, 6)].iter().for_each(|&(r, c)| y.set(r, c, 7));
        assert!(learn_stamp(&[x.clone()], &[&y]).is_none()); // each stamp seen once only
        let (fx, fy) = (FlipH.apply(&x).unwrap(), FlipH.apply(&y).unwrap());
        let t = learn_stamp(&[x.clone(), fx], &[&y, &fy]).unwrap();
        let z = g(&[&[0, 0, 0], &[0, 2, 0], &[0, 0, 0]]);
        assert_eq!(Stamp(t).apply(&z).unwrap(), g(&[&[4, 0, 4], &[0, 2, 0], &[4, 0, 4]]));
        assert!(learn_stamp(&[x.clone()], &[&x]).is_none());
    }

    #[test]
    fn search_respects_time_budget() {
        // A noisy 30x30 task with no solution: the search must stop on time.
        let mut x = Grid::new(30, 30, 0);
        let mut y = Grid::new(30, 30, 0);
        for i in 0..900 {
            x.c[i] = ((i * 7 + i / 13) % 10) as u8;
            y.c[i] = ((i * 3 + i / 7) % 10) as u8;
        }
        let budget = Budget { time: Duration::from_millis(100), ..Budget::default() };
        let t = Instant::now();
        let r = search_prior(&[(x.clone(), y)], &[x], &Prior::uniform(), MAX_DEPTH, &budget);
        assert!(r.found.is_empty());
        assert!(r.nodes > 0);
        assert!(t.elapsed() < Duration::from_millis(600), "{:?}", t.elapsed());
    }
}
