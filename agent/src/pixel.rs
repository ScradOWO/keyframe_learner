//! L0: a top-down room seen only as raw RGB pixels (48x48, f32 in [0,1]).
//!
//! 12x12 cells of 4x4 pixels; the border is wall. One body (the agent), pushable blocks, autonomous
//! distractors, static items. Body, block, distractor and item colors/textures and the background are
//! re-randomized every episode (= every seed). Every frame gets a global brightness jitter and per-pixel
//! noise. Positions are public for EVALUATION ONLY; the learner sees `frame()` and nothing else.

use keyframe::model::Rng;

pub const CELL: usize = 4; // pixels per cell side
pub const G: usize = 12; // cells per side
pub const PX: usize = CELL * G; // 48
pub const FRAME: usize = PX * PX * 3;
pub const ACTIONS: usize = 5; // 0 up, 1 down, 2 left, 3 right, 4 no-op
pub const NOOP: usize = 4;
const N_BLOCKS: usize = 3;
const N_DISTRACTORS: usize = 3; // 2 random walkers + 1 patroller
const N_ITEMS: usize = 4;
const WALK_P: f32 = 0.8; // a random walker tries to move on 80% of steps (body moves on ~80% too: 4 of 5 actions)
const JITTER: f32 = 0.15; // brightness factor in [1-J, 1+J] per frame
const NOISE: f32 = 0.03; // per-pixel uniform noise half-width

pub type Pos = (usize, usize); // (x, y) in cells (in pixels inside `Truth` and `SubWorld`)

type Tex = Vec<f32>; // CELL*CELL*3

pub fn neighbor((x, y): Pos, a: usize) -> Pos {
    match a {
        0 => (x, y - 1),
        1 => (x, y + 1),
        2 => (x - 1, y),
        3 => (x + 1, y),
        _ => (x, y),
    }
}

fn wall((x, y): Pos) -> bool {
    x == 0 || y == 0 || x == G - 1 || y == G - 1
}

/// A random base color plus per-pixel variation.
fn texture(r: &mut Rng, spread: f32) -> Tex {
    let base = [r.uniform(), r.uniform(), r.uniform()];
    (0..CELL * CELL * 3).map(|i| (base[i % 3] + spread * (2.0 * r.uniform() - 1.0)).clamp(0.0, 1.0)).collect()
}

pub struct World {
    pub body: Pos,
    pub blocks: Vec<Pos>,
    pub distractors: Vec<Pos>,
    pub items: Vec<Pos>,
    pub slide: bool, // L8 momentum world: a pushed block slides on until a wall, item or block stops it (default off)
    patrol_dir: usize, // distractor 2 walks left/right, bouncing off walls
    bg: Vec<f32>,      // background + walls, FRAME floats
    body_tex: Tex,
    block_tex: Vec<Tex>,
    dis_tex: Vec<Tex>,
    item_tex: Vec<Tex>,
    noise: Rng,
    drng: Rng, // distractor motion: its own stream, never touched by actions
}

impl World {
    pub fn new(seed: u64) -> Self {
        let mut r = Rng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(11));
        let mut taken: Vec<Pos> = Vec::new();
        let mut place = |r: &mut Rng| loop {
            let p = (1 + r.below(G - 2), 1 + r.below(G - 2));
            if !taken.contains(&p) {
                taken.push(p);
                return p;
            }
        };
        let body = place(&mut r);
        let blocks = (0..N_BLOCKS).map(|_| place(&mut r)).collect();
        let distractors = (0..N_DISTRACTORS).map(|_| place(&mut r)).collect();
        let items = (0..N_ITEMS).map(|_| place(&mut r)).collect();
        let floor = [r.uniform(), r.uniform(), r.uniform()];
        let mut bg = vec![0f32; FRAME];
        for y in 0..PX {
            for x in 0..PX {
                let w = wall((x / CELL, y / CELL));
                for c in 0..3 {
                    let v = if w { 0.15 + 0.1 * r.uniform() } else { floor[c] + 0.25 * (2.0 * r.uniform() - 1.0) };
                    bg[(y * PX + x) * 3 + c] = v.clamp(0.0, 1.0);
                }
            }
        }
        World {
            body,
            blocks,
            distractors,
            items,
            slide: false,
            patrol_dir: 3,
            bg,
            body_tex: texture(&mut r, 0.15),
            block_tex: (0..N_BLOCKS).map(|_| texture(&mut r, 0.15)).collect(),
            dis_tex: (0..N_DISTRACTORS).map(|_| texture(&mut r, 0.15)).collect(),
            item_tex: (0..N_ITEMS).map(|_| texture(&mut r, 0.15)).collect(),
            noise: Rng::new(seed ^ 0x5EED_0001),
            drng: Rng::new(seed ^ 0x5EED_0002),
        }
    }

    fn solid(&self, p: Pos) -> bool {
        wall(p) || self.items.contains(&p)
    }

    /// Moves the body (pushing a block if it walks into one), then the distractors.
    /// Returns the index of the block pushed this step, if any.
    pub fn step(&mut self, a: usize) -> Option<usize> {
        let mut pushed = None;
        if a != NOOP {
            let q = neighbor(self.body, a);
            if !self.solid(q) {
                match self.blocks.iter().position(|&b| b == q) {
                    None => self.body = q,
                    Some(i) => {
                        let free = |p: Pos| !self.solid(p) && !self.blocks.contains(&p);
                        let mut r = neighbor(q, a);
                        if free(r) {
                            while self.slide && free(neighbor(r, a)) {
                                r = neighbor(r, a);
                            }
                            self.blocks[i] = r;
                            self.body = q;
                            pushed = Some(i);
                        }
                    }
                }
            }
        }
        // Distractors see only walls, so their paths cannot depend on the agent (they may overlap things).
        for i in 0..self.distractors.len() {
            let d = self.distractors[i];
            if i == 2 {
                if wall(neighbor(d, self.patrol_dir)) {
                    self.patrol_dir = 5 - self.patrol_dir; // 2 <-> 3
                }
                self.distractors[i] = neighbor(d, self.patrol_dir);
            } else if self.drng.uniform() < WALK_P {
                let q = neighbor(d, self.drng.below(4));
                if !wall(q) {
                    self.distractors[i] = q;
                }
            }
        }
        pushed
    }

    /// The only thing the learner sees. Draw order: background, items, blocks, distractors, body.
    pub fn frame(&mut self) -> Vec<f32> {
        let t = World::truth(self);
        self.paint(&t)
    }

    /// Cell positions as pixel positions (top-left of each object). EVALUATION ONLY.
    pub fn truth(&self) -> Truth {
        let px = |v: &[Pos]| v.iter().map(|&(x, y)| (x * CELL, y * CELL)).collect();
        Truth { body: (self.body.0 * CELL, self.body.1 * CELL), blocks: px(&self.blocks), distractors: px(&self.distractors), items: px(&self.items) }
    }

    /// Draws this episode's textures at pixel positions `t`, then brightness jitter and noise.
    fn paint(&mut self, t: &Truth) -> Vec<f32> {
        let mut f = self.bg.clone();
        let mut draw = |p: Pos, tex: &Tex| {
            for y in 0..CELL {
                for x in 0..CELL {
                    for c in 0..3 {
                        f[((p.1 + y) * PX + p.0 + x) * 3 + c] = tex[(y * CELL + x) * 3 + c];
                    }
                }
            }
        };
        t.items.iter().zip(&self.item_tex).for_each(|(&p, tex)| draw(p, tex));
        t.blocks.iter().zip(&self.block_tex).for_each(|(&p, tex)| draw(p, tex));
        t.distractors.iter().zip(&self.dis_tex).for_each(|(&p, tex)| draw(p, tex));
        draw(t.body, &self.body_tex);
        let b = 1.0 + JITTER * (2.0 * self.noise.uniform() - 1.0);
        for v in f.iter_mut() {
            *v = (*v * b + NOISE * (2.0 * self.noise.uniform() - 1.0)).clamp(0.0, 1.0);
        }
        f
    }
}

/// Ground-truth object positions in pixels (top-left of each CELL x CELL object). EVALUATION ONLY.
#[derive(Clone, Debug, PartialEq)]
pub struct Truth {
    pub body: Pos,
    pub blocks: Vec<Pos>,
    pub distractors: Vec<Pos>,
    pub items: Vec<Pos>,
}

/// Object ids used by `Truth::ids`: body, then blocks, distractors, items.
pub const N_OBJECTS: usize = 1 + N_BLOCKS + N_DISTRACTORS + N_ITEMS;

impl Truth {
    /// The CELL-sized patch holding most of an object at pixel position `p` (ties go down/right).
    pub fn home(p: Pos) -> Pos {
        ((p.0 + CELL / 2) / CELL, (p.1 + CELL / 2) / CELL)
    }
    /// Per-pixel object id, top object wins (same draw order as the frame): -1 = background or wall,
    /// 0 = body, 1.. = blocks, then distractors, then items.
    pub fn ids(&self) -> Vec<i8> {
        let mut m = vec![-1i8; PX * PX];
        let nb = self.blocks.len();
        let nd = self.distractors.len();
        let objs = self.items.iter().enumerate().map(|(i, &p)| (p, 1 + nb + nd + i)).chain(self.blocks.iter().enumerate().map(|(i, &p)| (p, 1 + i))).chain(self.distractors.iter().enumerate().map(|(i, &p)| (p, 1 + nb + i))).chain(std::iter::once((self.body, 0)));
        for (p, id) in objs {
            for y in p.1..p.1 + CELL {
                for x in p.0..p.0 + CELL {
                    m[y * PX + x] = id as i8;
                }
            }
        }
        m
    }
    /// 0 body, 1 block, 2 distractor, 3 static item, 4 background, for an id from `ids`.
    pub fn kind(&self, id: i8) -> usize {
        let (nb, nd) = (self.blocks.len() as i8, self.distractors.len() as i8);
        match id {
            -1 => 4,
            0 => 0,
            i if i <= nb => 1,
            i if i <= nb + nd => 2,
            _ => 3,
        }
    }
}

/// What a learner may do with a world: act, look. `truth` is for scoring only.
pub trait Room {
    fn step(&mut self, a: usize) -> Option<usize>;
    fn frame(&mut self) -> Vec<f32>;
    fn truth(&self) -> Truth;
}

impl Room for World {
    fn step(&mut self, a: usize) -> Option<usize> {
        World::step(self, a)
    }
    fn frame(&mut self) -> Vec<f32> {
        World::frame(self)
    }
    fn truth(&self) -> Truth {
        World::truth(self)
    }
}

// L1b: the same room with 1-px positions and variable speed. Objects keep the 4x4 size, but sit at any
// pixel, so they straddle up to 4 patches and the patch grid no longer aligns with object boundaries.
const MAX_SPEED: usize = 3; // px per step, drawn uniformly in 1..=MAX_SPEED per step for body and distractors
pub(crate) const LO: usize = CELL; // object top-left range inside the walls
pub(crate) const HI: usize = PX - 2 * CELL;

pub(crate) fn inside(p: Pos) -> Option<Pos> {
    (p.0 >= LO && p.0 <= HI && p.1 >= LO && p.1 <= HI).then_some(p)
}

pub(crate) fn overlap(a: Pos, b: Pos) -> bool {
    a.0.abs_diff(b.0) < CELL && a.1.abs_diff(b.1) < CELL
}

pub struct SubWorld {
    pub t: Truth, // pixel positions; EVALUATION ONLY
    patrol_dir: usize,
    look: World, // background, textures, noise and distractor streams of the cell world with the same seed
    srng: Rng,   // body speed: its own stream, so distractor paths cannot depend on actions
}

impl SubWorld {
    pub fn new(seed: u64) -> Self {
        let look = World::new(seed);
        let mut r = Rng::new(seed ^ 0x5EED_0003);
        let mut taken: Vec<Pos> = Vec::new();
        let mut place = |r: &mut Rng| loop {
            let p = (LO + r.below(HI - LO + 1), LO + r.below(HI - LO + 1));
            if taken.iter().all(|&q| p.0.abs_diff(q.0) > CELL || p.1.abs_diff(q.1) > CELL) {
                taken.push(p);
                return p;
            }
        };
        let body = place(&mut r);
        let blocks = (0..N_BLOCKS).map(|_| place(&mut r)).collect();
        let distractors = (0..N_DISTRACTORS).map(|_| place(&mut r)).collect();
        let items = (0..N_ITEMS).map(|_| place(&mut r)).collect();
        SubWorld { t: Truth { body, blocks, distractors, items }, patrol_dir: 3, look, srng: Rng::new(seed ^ 0x5EED_0004) }
    }

    /// The body moves 1-3 px, one px at a time; a px step into blocks pushes them unless any is stuck.
    pub fn step(&mut self, a: usize) -> Option<usize> {
        let t = &mut self.t;
        let mut pushed = None;
        if a != NOOP {
            for _ in 0..1 + self.srng.below(MAX_SPEED) {
                let Some(q) = inside(neighbor(t.body, a)) else { break };
                if t.items.iter().any(|&i| overlap(i, q)) {
                    break;
                }
                let hit: Vec<usize> = (0..t.blocks.len()).filter(|&i| overlap(t.blocks[i], q)).collect();
                let free = |p: Pos| !t.items.iter().any(|&i| overlap(i, p)) && !(0..t.blocks.len()).any(|j| !hit.contains(&j) && overlap(t.blocks[j], p));
                let Some(moved) = hit.iter().map(|&i| inside(neighbor(t.blocks[i], a)).filter(|&p| free(p))).collect::<Option<Vec<Pos>>>() else { break };
                for (&i, p) in hit.iter().zip(moved) {
                    t.blocks[i] = p;
                    pushed = Some(i);
                }
                t.body = q;
            }
        }
        let dr = &mut self.look.drng;
        for i in 0..t.distractors.len() {
            let mut d = t.distractors[i];
            if i == 2 {
                for _ in 0..1 + dr.below(MAX_SPEED) {
                    if inside(neighbor(d, self.patrol_dir)).is_none() {
                        self.patrol_dir = 5 - self.patrol_dir;
                    }
                    d = neighbor(d, self.patrol_dir);
                }
            } else if dr.uniform() < WALK_P {
                let dir = dr.below(4);
                for _ in 0..1 + dr.below(MAX_SPEED) {
                    match inside(neighbor(d, dir)) {
                        Some(q) => d = q,
                        None => break,
                    }
                }
            }
            t.distractors[i] = d;
        }
        pushed
    }
}

impl Room for SubWorld {
    fn step(&mut self, a: usize) -> Option<usize> {
        SubWorld::step(self, a)
    }
    fn frame(&mut self) -> Vec<f32> {
        self.look.paint(&self.t)
    }
    fn truth(&self) -> Truth {
        self.t.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_is_deterministic_given_seed() {
        let (mut a, mut b) = (World::new(5), World::new(5));
        let mut r = Rng::new(9);
        for _ in 0..200 {
            let act = r.below(ACTIONS);
            assert_eq!(a.step(act), b.step(act));
            assert_eq!(a.frame(), b.frame());
        }
        assert_ne!(World::new(5).frame(), World::new(6).frame());
        assert_ne!(World::new(5).body_tex, World::new(6).body_tex, "body texture re-randomized per episode");
    }

    #[test]
    fn body_pushes_a_block_one_step_unless_blocked() {
        let mut w = World::new(1);
        w.items.clear();
        w.distractors.clear();
        w.body = (3, 3);
        w.blocks = vec![(4, 3), (9, 3), (10, 3)];
        assert_eq!(w.step(3), Some(0));
        assert_eq!((w.body, w.blocks[0]), ((4, 3), (5, 3)));
        // Blocks 1 and 2 are in a row against the wall: pushing them does nothing.
        w.body = (8, 3);
        assert_eq!(w.step(3), None);
        assert_eq!((w.body, w.blocks[1], w.blocks[2]), ((8, 3), (9, 3), (10, 3)));
        // A block against the wall cannot move either.
        w.body = (10, 2);
        w.blocks[2] = (10, 1);
        assert_eq!(w.step(0), None);
        assert_eq!(w.body, (10, 2));
    }

    #[test]
    fn momentum_block_slides_until_stopped() {
        let mut w = World::new(1);
        w.slide = true;
        w.distractors.clear();
        w.items = vec![(8, 5)];
        w.body = (2, 3);
        w.blocks = vec![(3, 3), (10, 6), (5, 5)];
        assert_eq!(w.step(3), Some(0));
        assert_eq!((w.body, w.blocks[0]), ((3, 3), (10, 3)), "slides to the wall; the body moves one cell");
        w.body = (4, 5);
        assert_eq!(w.step(3), Some(2));
        assert_eq!(w.blocks[2], (7, 5), "stopped by an item");
        w.body = (10, 7);
        assert_eq!(w.step(0), Some(1));
        assert_eq!(w.blocks[1], (10, 4), "stopped by another block");
        w.body = (9, 4);
        assert_eq!(w.step(3), None, "a block against the wall does not move");
        assert_eq!((w.body, w.blocks[1]), ((9, 4), (10, 4)));
    }

    #[test]
    fn distractors_ignore_actions() {
        let (mut a, mut b) = (World::new(3), World::new(3));
        let (mut ra, mut rb) = (Rng::new(1), Rng::new(2));
        let mut differed = false;
        for _ in 0..500 {
            a.step(ra.below(ACTIONS));
            b.step(rb.below(ACTIONS));
            assert_eq!(a.distractors, b.distractors);
            differed |= a.body != b.body;
        }
        assert!(differed, "bodies should diverge, otherwise the test is vacuous");
    }

    #[test]
    fn subpixel_body_moves_one_to_three_px_and_pushes() {
        let mut w = SubWorld::new(1);
        w.t.items.clear();
        w.t.distractors.clear();
        w.t.body = (4, 10);
        w.t.blocks = vec![(38, 11), (36, 30), (40, 30)];
        let mut speeds = std::collections::BTreeSet::new();
        for _ in 0..30 {
            let x = w.t.body.0;
            w.step(3);
            if w.t.blocks[0] != (38, 11) {
                break;
            }
            speeds.insert(w.t.body.0 - x);
        }
        assert_eq!(speeds.into_iter().collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(w.t.blocks[0].0, w.t.body.0 + CELL, "pushed block sits flush against the body");
        assert_eq!(w.t.blocks[0].1, 11);
        // Blocks 1 and 2 touch the wall in a row: pushing them right does nothing.
        w.t.body = (32, 30);
        assert_eq!(w.step(3), None);
        assert_eq!((w.t.body, w.t.blocks[1]), ((32, 30), (36, 30)));
        assert!(Truth::home((5, 5)) == (1, 1) && Truth::home((6, 6)) == (2, 2));
    }

    #[test]
    fn subpixel_distractors_ignore_actions_and_world_matches_cells_look() {
        let (mut a, mut b) = (SubWorld::new(3), SubWorld::new(3));
        let (mut ra, mut rb) = (Rng::new(1), Rng::new(2));
        let mut differed = false;
        for _ in 0..500 {
            a.step(ra.below(ACTIONS));
            b.step(rb.below(ACTIONS));
            assert_eq!(a.t.distractors, b.t.distractors);
            differed |= a.t.body != b.t.body;
        }
        assert!(differed);
        // The cell world renders exactly as before through the shared painter.
        let w = World::new(2);
        let ids = World::truth(&w).ids();
        assert_eq!(ids[(w.body.1 * CELL + 1) * PX + w.body.0 * CELL + 2], 0);
        assert_eq!(World::truth(&w).kind(ids[0]), 4);
    }
}
