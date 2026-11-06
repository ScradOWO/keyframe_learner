//! EMNIST (real handwriting, NIST SD19) as a grade source. Files come from scripts/extract_emnist.sh.
//! Official train/test splits; val = a seeded 10% of train (EMNIST has no writer ids, so val shares writers
//! with train). Images are stored transposed in EMNIST; they are flipped back to upright here.

use crate::data::{Grade, PIXELS, SIDE, Sample};
use crate::model::Rng;
use std::path::PathBuf;

/// Training images kept per class (subsample, for sleep and 1-NN cost) and exam images per class.
pub const TRAIN_PER_CLASS: usize = 500;
pub const TEST_PER_CLASS: usize = 400;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("datasets/emnist")
}

/// Parse an IDX file: images (magic 0x803) as rows of 28x28 bytes, or labels (magic 0x801) as bytes.
fn idx(path: &PathBuf, magic: u32) -> Vec<u8> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e} (run scripts/extract_emnist.sh)", path.display()));
    let m = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    assert_eq!(m, magic, "{}: bad IDX magic {m:#x}", path.display());
    let n = u32::from_be_bytes([b[4], b[5], b[6], b[7]]) as usize;
    let header = if magic == 0x803 { 16 } else { 8 };
    let per = if magic == 0x803 { PIXELS } else { 1 };
    assert_eq!(b.len(), header + n * per, "{}: truncated", path.display());
    b[header..].to_vec()
}

/// `split` is "letters" or "digits". Labels: letters 1..=26 -> grade.first_label + 0..26; digits 0..=9 -> first_label + 0..10.
/// Groups carry their split as a prefix ("train:", "val:", "exam:"), which data::split_of honors.
pub fn load(split: &str, grade: &Grade, seed: u64) -> Vec<Sample> {
    let offset = if split == "letters" { 1 } else { 0 };
    let mut out = Vec::new();
    for (part, cap) in [("train", TRAIN_PER_CLASS), ("test", TEST_PER_CLASS)] {
        let imgs = idx(&dir().join(format!("emnist-{split}-{part}-images-idx3-ubyte")), 0x803);
        let labs = idx(&dir().join(format!("emnist-{split}-{part}-labels-idx1-ubyte")), 0x801);
        let mut order: Vec<usize> = (0..labs.len()).collect();
        let mut r = Rng::new(seed ^ if part == "train" { 0xE_1 } else { 0xE_2 });
        for i in (1..order.len()).rev() {
            order.swap(i, r.below(i + 1)); // test labels are sorted by class: shuffle before capping
        }
        let mut taken = vec![0usize; grade.chars.len()];
        for i in order {
            let c = labs[i] as usize - offset;
            if c >= taken.len() || taken[c] >= cap {
                continue;
            }
            taken[c] += 1;
            let raw = &imgs[i * PIXELS..(i + 1) * PIXELS];
            let px: Vec<f32> = (0..PIXELS).map(|k| raw[(k % SIDE) * SIDE + k / SIDE] as f32 / 255.0).collect(); // transpose
            let group = match part {
                "test" => "exam:emnist".to_string(),
                _ if r.below(10) == 0 => "val:emnist".to_string(),
                _ => "train:emnist".to_string(),
            };
            out.push(Sample { px, label: grade.first_label + c, group });
        }
        assert!(taken.iter().all(|&t| t == cap), "{split}/{part}: fewer than {cap} samples for some class: {taken:?}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the extracted dataset: cargo test --release -- --ignored emnist --nocapture
    #[test]
    #[ignore]
    fn emnist_loads_balanced_upright() {
        let g = &crate::data::grades()[0];
        let v = load("letters", g, 0);
        assert_eq!(v.len(), 26 * (TRAIN_PER_CLASS + TEST_PER_CLASS));
        assert!(v.iter().all(|s| s.label < 26 && s.px.iter().all(|p| (0.0..=1.0).contains(p))));
        let a = v.iter().find(|s| s.label == 0 && s.group.starts_with("exam")).unwrap();
        for row in 0..SIDE {
            println!("{}", (0..SIDE).map(|c| if a.px[row * SIDE + c] > 0.5 { '#' } else { '.' }).collect::<String>());
        }
    }
}
