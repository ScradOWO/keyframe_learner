//! Baseline: ordinary MLP trained by backprop + SGD, one grade after another, no replay.

use crate::model::Rng;

pub struct Mlp {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    nin: usize,
    nh: usize,
    nout: usize,
}

impl Mlp {
    pub fn new(nin: usize, nh: usize, nout: usize, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let mut init = |n: usize, fan: usize| -> Vec<f32> {
            let s = (2.0 / fan as f32).sqrt();
            (0..n).map(|_| (r.uniform() * 2.0 - 1.0) * s).collect()
        };
        Mlp { w1: init(nin * nh, nin), b1: vec![0.0; nh], w2: init(nh * nout, nh), b2: vec![0.0; nout], nin, nh, nout }
    }

    fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let h: Vec<f32> = (0..self.nh)
            .map(|j| (self.b1[j] + (0..self.nin).map(|i| x[i] * self.w1[j * self.nin + i]).sum::<f32>()).max(0.0))
            .collect();
        let o: Vec<f32> = (0..self.nout)
            .map(|k| self.b2[k] + (0..self.nh).map(|j| h[j] * self.w2[k * self.nh + j]).sum::<f32>())
            .collect();
        (h, o)
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        let (_, o) = self.forward(x);
        (0..self.nout).max_by(|&a, &b| o[a].total_cmp(&o[b])).unwrap()
    }

    pub fn step(&mut self, x: &[f32], y: usize, lr: f32) {
        let (h, o) = self.forward(x);
        let m = o.iter().cloned().fold(f32::MIN, f32::max);
        let e: Vec<f32> = o.iter().map(|v| (v - m).exp()).collect();
        let z: f32 = e.iter().sum();
        let go: Vec<f32> = (0..self.nout).map(|k| e[k] / z - (k == y) as u8 as f32).collect();
        let mut gh = vec![0f32; self.nh];
        for k in 0..self.nout {
            for j in 0..self.nh {
                gh[j] += go[k] * self.w2[k * self.nh + j];
                self.w2[k * self.nh + j] -= lr * go[k] * h[j];
            }
            self.b2[k] -= lr * go[k];
        }
        for j in 0..self.nh {
            if h[j] <= 0.0 {
                continue;
            }
            for i in 0..self.nin {
                self.w1[j * self.nin + i] -= lr * gh[j] * x[i];
            }
            self.b1[j] -= lr * gh[j];
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut d, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    d / (na.sqrt() * nb.sqrt()).max(1e-9)
}

/// Nearest class mean by cosine (iCaRL-style NCM). Never forgets: a new class never touches old sums.
/// `add_sparse`/`predict_sparse` run it on the keyframe model's sparse codes: one keyframe per class, no growth, no sleep.
pub struct Ncm {
    sums: Vec<Vec<f32>>,
}

impl Ncm {
    pub fn new(n_out: usize, dim: usize) -> Self {
        Ncm { sums: vec![vec![0.0; dim]; n_out] }
    }
    pub fn add(&mut self, x: &[f32], y: usize) {
        for (s, v) in self.sums[y].iter_mut().zip(x) {
            *s += v;
        }
    }
    pub fn add_sparse(&mut self, h: &[u32], y: usize) {
        for &i in h {
            self.sums[y][i as usize] += 1.0;
        }
    }
    fn best(&self, score: impl Fn(&[f32]) -> f32) -> Option<usize> {
        (0..self.sums.len())
            .filter(|&c| self.sums[c].iter().any(|&v| v != 0.0))
            .max_by(|&a, &b| score(&self.sums[a]).total_cmp(&score(&self.sums[b])))
    }
    pub fn predict(&self, x: &[f32]) -> Option<usize> {
        self.best(|s| cosine(x, s))
    }
    pub fn predict_sparse(&self, h: &[u32]) -> Option<usize> {
        self.best(|s| h.iter().map(|&i| s[i as usize]).sum::<f32>() / s.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9))
    }
}

/// 1-nearest neighbour by cosine over every training input: the "memorize everything" reference.
#[derive(Default)]
pub struct Knn {
    xs: Vec<(Vec<f32>, usize)>, // unit-normalized
}

impl Knn {
    pub fn add(&mut self, x: &[f32], y: usize) {
        let n = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
        self.xs.push((x.iter().map(|v| v / n).collect(), y));
    }
    /// Random subset of n stored inputs: 1-NN on the same memory budget as another learner.
    pub fn subsample(&self, n: usize, rng: &mut crate::model::Rng) -> Knn {
        let mut idx: Vec<usize> = (0..self.xs.len()).collect();
        for i in (1..idx.len()).rev() {
            idx.swap(i, rng.below(i + 1));
        }
        Knn { xs: idx.into_iter().take(n).map(|i| self.xs[i].clone()).collect() }
    }
    pub fn predict(&self, x: &[f32]) -> Option<usize> {
        self.xs
            .iter()
            .map(|(t, y)| (t.iter().zip(x).map(|(a, b)| a * b).sum::<f32>(), *y))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|b| b.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ncm_and_knn_pick_the_close_class() {
        let (a, b) = (vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 1.0]);
        let mut ncm = Ncm::new(3, 3);
        let mut knn = Knn::default();
        ncm.add(&a, 0);
        ncm.add(&b, 2);
        knn.add(&a, 0);
        knn.add(&b, 2);
        assert_eq!(ncm.predict(&[0.9, 0.1, 0.0]), Some(0));
        assert_eq!(knn.predict(&[0.0, 0.8, 0.9]), Some(2));
        let mut sparse = Ncm::new(2, 8);
        sparse.add_sparse(&[0, 1], 0);
        sparse.add_sparse(&[5, 6], 1);
        assert_eq!(sparse.predict_sparse(&[5, 7]), Some(1));
    }
}
