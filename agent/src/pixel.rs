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

pub type Pos = (usize, usize); // (x, y) in cells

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
                        let r = neighbor(q, a);
                        if !self.solid(r) && !self.blocks.contains(&r) {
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
        let mut f = self.bg.clone();
        let mut draw = |p: Pos, t: &Tex| {
            for y in 0..CELL {
                for x in 0..CELL {
                    for c in 0..3 {
                        f[((p.1 * CELL + y) * PX + p.0 * CELL + x) * 3 + c] = t[(y * CELL + x) * 3 + c];
                    }
                }
            }
        };
        self.items.iter().zip(&self.item_tex).for_each(|(&p, t)| draw(p, t));
        self.blocks.iter().zip(&self.block_tex).for_each(|(&p, t)| draw(p, t));
        self.distractors.iter().zip(&self.dis_tex).for_each(|(&p, t)| draw(p, t));
        draw(self.body, &self.body_tex);
        let b = 1.0 + JITTER * (2.0 * self.noise.uniform() - 1.0);
        for v in f.iter_mut() {
            *v = (*v * b + NOISE * (2.0 * self.noise.uniform() - 1.0)).clamp(0.0, 1.0);
        }
        f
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
}
