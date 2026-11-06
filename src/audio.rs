//! Audio modality: espeak-ng speaks each symbol in many voices; clips become 32x24 log-mel images.

use crate::data::{Grade, Sample};
use std::process::Command;

pub const MELS: usize = 32;
pub const FRAMES: usize = 24;
pub const DIM: usize = MELS * FRAMES;
const RATE: f32 = 22050.0;
const WIN: usize = 512;
const HOP: usize = 256;

const ACCENTS: [&str; 8] = ["en-gb", "en-us", "en-gb-scotland", "en-gb-x-gbclan", "en-gb-x-rp", "en-gb-x-gbcwmd", "en-029", "en-us-nyc"];
// Speaker identities. Exams hold out whole speakers (see data::split_of), never just clips.
const SPEAKERS: [&str; 38] = [
    "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "f1", "f2", "f3", "f4", "f5", "adam", "Alex", "Alicia", "Andrea", "Andy",
    "Annie", "aunty", "belinda", "benjamin", "caleb", "david", "ed", "edward", "grandma", "grandpa", "ian", "john", "linda",
    "max", "Michael", "paul", "quincy", "rob", "robert", "steph",
];

/// Mono samples in [-1,1] from espeak-ng's 22050 Hz 16-bit WAV on stdout.
fn synth(voice: &str, text: &str) -> Option<Vec<f32>> {
    let out = Command::new("espeak-ng").args(["-v", voice, "--stdout", text]).output().ok()?;
    let b = out.stdout;
    let at = b.windows(4).position(|w| w == b"data")? + 8;
    Some(b[at..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect())
}

/// In-place radix-2 FFT. `re.len()` must be a power of two.
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / len as f32;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f32).cos(), (ang * k as f32).sin());
                let (a, b) = (s + k, s + k + len / 2);
                let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// Triangular mel filters, 60 Hz to 8 kHz.
fn mel_bank() -> Vec<Vec<(usize, f32)>> {
    let mel = |f: f32| 2595.0 * (1.0 + f / 700.0).log10();
    let hz = |m: f32| 700.0 * (10f32.powf(m / 2595.0) - 1.0);
    let (lo, hi) = (mel(60.0), mel(8000.0));
    let edges: Vec<f32> = (0..MELS + 2).map(|i| hz(lo + (hi - lo) * i as f32 / (MELS + 1) as f32) * WIN as f32 / RATE).collect();
    (0..MELS)
        .map(|m| {
            let (l, c, r) = (edges[m], edges[m + 1], edges[m + 2]);
            (l.floor() as usize..=r.ceil() as usize)
                .filter_map(|b| {
                    let f = b as f32;
                    let w = if f < c { (f - l) / (c - l) } else { (r - f) / (r - c) };
                    (w > 0.0).then_some((b, w))
                })
                .collect()
        })
        .collect()
}

/// Log-mel spectrogram, silence trimmed, time squeezed to FRAMES, values in [0,1]. Layout [frame][mel].
pub fn features(x: &[f32], bank: &[Vec<(usize, f32)>]) -> Option<Vec<f32>> {
    if x.len() < WIN {
        return None;
    }
    let hann: Vec<f32> = (0..WIN).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / WIN as f32).cos()).collect();
    let mut spec = Vec::new();
    let mut energy = Vec::new();
    for s in (0..=x.len() - WIN).step_by(HOP) {
        let mut re: Vec<f32> = (0..WIN).map(|i| x[s + i] * hann[i]).collect();
        let mut im = vec![0f32; WIN];
        fft(&mut re, &mut im);
        let pow: Vec<f32> = (0..=WIN / 2).map(|b| re[b] * re[b] + im[b] * im[b]).collect();
        energy.push(pow.iter().sum::<f32>());
        spec.push(bank.iter().map(|f| (f.iter().map(|&(b, w)| pow[b] * w).sum::<f32>() + 1e-6).ln()).collect::<Vec<f32>>());
    }
    let peak = energy.iter().cloned().fold(0.0, f32::max);
    let first = energy.iter().position(|&e| e > peak * 1e-3)?;
    let last = energy.iter().rposition(|&e| e > peak * 1e-3)?;
    let voiced = &spec[first..=last];
    let top = voiced.iter().flatten().cloned().fold(f32::MIN, f32::max);
    let mut out = vec![0f32; DIM];
    for t in 0..FRAMES {
        let (a, b) = (t * voiced.len() / FRAMES, ((t + 1) * voiced.len() / FRAMES).max(t * voiced.len() / FRAMES + 1));
        for m in 0..MELS {
            let v = voiced[a..b.min(voiced.len())].iter().map(|f| f[m]).sum::<f32>() / (b.min(voiced.len()) - a) as f32;
            out[t * MELS + m] = ((v - top + 10.0) / 10.0).clamp(0.0, 1.0); // 10 nats (~43 dB) of range
        }
    }
    Some(out)
}

/// Every symbol of a grade spoken by every accent x speaker. Group = speaker.
pub fn load(grade: &Grade) -> Vec<Sample> {
    let bank = mel_bank();
    let jobs: Vec<(usize, &str, &str)> = grade
        .chars
        .iter()
        .enumerate()
        .flat_map(|(i, _)| ACCENTS.iter().flat_map(move |a| SPEAKERS.iter().map(move |s| (i, *a, *s))))
        .collect();
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let chunk = jobs.len().div_ceil(threads);
    std::thread::scope(|sc| {
        let handles: Vec<_> = jobs
            .chunks(chunk)
            .map(|part| {
                let bank = &bank;
                sc.spawn(move || {
                    part.iter()
                        .filter_map(|&(i, acc, spk)| {
                            let wav = synth(&format!("{acc}+{spk}"), &grade.chars[i].to_string())?;
                            Some(Sample { px: features(&wav, bank)?, label: grade.first_label + i, group: spk.to_string() })
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_finds_pure_tone() {
        let n = 64;
        let mut re: Vec<f32> = (0..n).map(|i| (2.0 * std::f32::consts::PI * 5.0 * i as f32 / n as f32).cos()).collect();
        let mut im = vec![0f32; n];
        fft(&mut re, &mut im);
        let mag: Vec<f32> = (0..n / 2).map(|b| re[b].hypot(im[b])).collect();
        let peak = (0..n / 2).max_by(|&a, &b| mag[a].total_cmp(&mag[b])).unwrap();
        assert_eq!(peak, 5);
    }
}
