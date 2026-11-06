//! 15x15 grid world: four rooms joined by doorways, colored floor patches, a switch that toggles a
//! lamp in the next room, and a 2x2 "noisy TV" whose colors are re-randomized every step.

use keyframe::model::Rng;

pub const W: usize = 15;
pub const VIEW: usize = 5; // egocentric window side
pub const TYPES: usize = 8;
pub const OBS: usize = VIEW * VIEW * TYPES;

// Tile types (one-hot index in the observation).
pub const FLOOR: u8 = 0;
pub const WALL: u8 = 1;
pub const RED: u8 = 2;
pub const GREEN: u8 = 3;
pub const BLUE: u8 = 4;
pub const SWITCH: u8 = 5;
pub const LAMP_OFF: u8 = 6;
pub const LAMP_ON: u8 = 7;

pub const START: (usize, usize) = (2, 2);
pub const SWITCH_AT: (usize, usize) = (6, 5); // top-left room
pub const LAMP_AT: (usize, usize) = (8, 5); // top-right room, two cells away through the wall: visible from the switch
pub const TV: [(usize, usize); 4] = [(12, 12), (13, 12), (12, 13), (13, 13)];
const TV_COLORS: [u8; 4] = [FLOOR, RED, GREEN, BLUE];

/// Cell index of (x, y).
pub fn idx((x, y): (usize, usize)) -> usize {
    y * W + x
}

/// Static layout (TV cells hold FLOOR here; their shown color lives in `Env::tv`).
pub fn layout() -> Vec<u8> {
    let mut g = vec![FLOOR; W * W];
    for i in 0..W {
        for c in [(i, 0), (i, W - 1), (0, i), (W - 1, i), (7, i), (i, 7)] {
            g[idx(c)] = WALL;
        }
    }
    for door in [(7, 3), (7, 11), (3, 7), (11, 7)] {
        g[idx(door)] = FLOOR;
    }
    let patches = [(2, 4, RED), (3, 4, RED), (4, 4, RED), (9, 2, GREEN), (10, 2, GREEN), (9, 3, GREEN), (2, 10, BLUE), (2, 11, BLUE), (4, 12, BLUE), (5, 12, BLUE), (9, 9, RED)];
    for (x, y, t) in patches {
        g[idx((x, y))] = t;
    }
    g[idx(SWITCH_AT)] = SWITCH;
    g[idx(LAMP_AT)] = LAMP_OFF;
    g
}

pub fn walkable(t: u8) -> bool {
    !matches!(t, WALL | LAMP_OFF | LAMP_ON)
}

/// Cells reachable from START by BFS over walkable tiles.
pub fn reachable() -> Vec<bool> {
    let g = layout();
    let mut seen = vec![false; W * W];
    let mut queue = std::collections::VecDeque::from([START]);
    seen[idx(START)] = true;
    while let Some(p) = queue.pop_front() {
        for a in 0..4 {
            let q = neighbor(p, a);
            if walkable(g[idx(q)]) && !seen[idx(q)] {
                seen[idx(q)] = true;
                queue.push_back(q);
            }
        }
    }
    seen
}

/// Actions: 0 up, 1 down, 2 left, 3 right. Never leaves the grid (the border is wall).
fn neighbor((x, y): (usize, usize), a: usize) -> (usize, usize) {
    match a {
        0 => (x, y.saturating_sub(1)),
        1 => (x, (y + 1).min(W - 1)),
        2 => (x.saturating_sub(1), y),
        _ => ((x + 1).min(W - 1), y),
    }
}

pub fn in_tv_region((x, y): (usize, usize)) -> bool {
    // Any cell whose 5x5 view contains a TV cell.
    TV.iter().any(|&(tx, ty)| x.abs_diff(tx) <= VIEW / 2 && y.abs_diff(ty) <= VIEW / 2)
}

pub struct Env {
    grid: Vec<u8>,
    tv: [u8; 4],
    pub lamp_on: bool,
    pub pos: (usize, usize),
    rng: Rng,
}

impl Env {
    pub fn new(seed: u64) -> Self {
        let mut e = Env { grid: layout(), tv: [FLOOR; 4], lamp_on: false, pos: START, rng: Rng::new(seed) };
        e.shuffle_tv();
        e
    }

    fn shuffle_tv(&mut self) {
        for t in self.tv.iter_mut() {
            *t = TV_COLORS[self.rng.below(4)];
        }
    }

    fn tile(&self, x: isize, y: isize) -> u8 {
        if x < 0 || y < 0 || x >= W as isize || y >= W as isize {
            return WALL;
        }
        let c = (x as usize, y as usize);
        if let Some(i) = TV.iter().position(|&t| t == c) {
            return self.tv[i];
        }
        match self.grid[idx(c)] {
            LAMP_OFF if self.lamp_on => LAMP_ON,
            t => t,
        }
    }

    /// Egocentric 5x5 window, one-hot per cell, flattened.
    pub fn view(&self) -> Vec<f32> {
        let mut v = vec![0f32; OBS];
        let r = (VIEW / 2) as isize;
        let (px, py) = (self.pos.0 as isize, self.pos.1 as isize);
        for dy in -r..=r {
            for dx in -r..=r {
                let cell = ((dy + r) as usize * VIEW + (dx + r) as usize) * TYPES;
                v[cell + self.tile(px + dx, py + dy) as usize] = 1.0;
            }
        }
        v
    }

    pub fn step(&mut self, a: usize) {
        let q = neighbor(self.pos, a);
        if walkable(self.grid[idx(q)]) {
            self.pos = q;
            if q == SWITCH_AT {
                self.lamp_on = !self.lamp_on;
            }
        }
        self.shuffle_tv();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_given_seed() {
        let (mut a, mut b) = (Env::new(7), Env::new(7));
        let mut r = Rng::new(1);
        for _ in 0..500 {
            let act = r.below(4);
            a.step(act);
            b.step(act);
            assert_eq!(a.view(), b.view());
            assert_eq!(a.pos, b.pos);
        }
        assert_ne!(Env::new(7).tv, Env::new(8).tv, "different seeds should give different TV noise");
    }

    #[test]
    fn bfs_reaches_every_walkable_cell_and_nothing_else() {
        let g = layout();
        let r = reachable();
        // 4 rooms of 6x6, minus the lamp, plus 4 doorways.
        assert_eq!(r.iter().filter(|&&b| b).count(), 4 * 36 - 1 + 4);
        for i in 0..W * W {
            assert_eq!(r[i], walkable(g[i]), "cell {i}");
        }
        assert!(r[idx(TV[3])] && r[idx(SWITCH_AT)] && !r[idx(LAMP_AT)]);
    }

    #[test]
    fn view_is_one_hot_and_switch_toggles_visible_lamp() {
        let mut e = Env::new(1);
        e.pos = (5, 5);
        let lamp_cell = (2 * VIEW + 4) * TYPES; // seen from the switch, the lamp is 2 cells right: row 2, column 4
        e.step(3); // onto the switch at (6,5)
        assert_eq!(e.pos, SWITCH_AT);
        let v = e.view();
        assert!(v.chunks(TYPES).all(|c| c.iter().sum::<f32>() == 1.0));
        assert_eq!(v[lamp_cell + LAMP_ON as usize], 1.0, "lamp two cells right is on after stepping on switch");
        e.step(2);
        e.step(3); // toggles again
        assert_eq!(e.view()[lamp_cell + LAMP_OFF as usize], 1.0);
    }
}
