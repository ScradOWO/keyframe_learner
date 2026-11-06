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
pub const SPEAKERS: [&str; 38] = [
    "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "f1", "f2", "f3", "f4", "f5", "adam", "Alex", "Alicia", "Andrea", "Andy",
    "Annie", "aunty", "belinda", "benjamin", "caleb", "david", "ed", "edward", "grandma", "grandpa", "ian", "john", "linda",
    "max", "Michael", "paul", "quincy", "rob", "robert", "steph",
];

/// Mono samples in [-1,1] from espeak-ng's 22050 Hz 16-bit WAV.
/// espeak-ng's breathy voices (f2, f3, f5, Alicia, ...) add noise whose seed differs between runs under load,
/// so ~9% of clips changed from run to run. Each clip is therefore synthesized once and cached on disk under
/// datasets/espeak/ (not in git); every later run reads identical audio.
pub fn synth(voice: &str, text: &str) -> Option<Vec<f32>> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("datasets/espeak");
    // Non-ASCII chars (Hindi words) become their code point, so different words never share a cache file.
    // ASCII texts map exactly as before, so existing cache files stay valid.
    let safe = |s: &str| {
        s.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '+' { c.to_string() } else if c.is_ascii() { "_".into() } else { format!("u{:x}", c as u32) })
            .collect::<String>()
    };
    let path = dir.join(format!("{}__{}.wav", safe(voice), safe(text)));
    let b = match std::fs::read(&path) {
        Ok(b) => b,
        Err(_) => {
            let out = Command::new("espeak-ng").args(["-v", voice, "--stdout", text]).output().ok()?;
            if out.stdout.len() > 44 && std::fs::create_dir_all(&dir).is_ok() {
                // Write to a unique temp name, then rename: atomic, so concurrent runs never read a partial file.
                let tmp = dir.join(format!(".{}.{}.tmp", path.file_name()?.to_string_lossy(), std::process::id()));
                if std::fs::write(&tmp, &out.stdout).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
            }
            out.stdout
        }
    };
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
pub fn mel_bank() -> Vec<Vec<(usize, f32)>> {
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

/// Training and exam clips kept per digit (subsample for sleep and 1-NN cost; exam takes up to this many).
pub const SC_TRAIN_PER_CLASS: usize = 500;
pub const SC_TEST_PER_CLASS: usize = 400;

/// Mono 16-bit PCM WAV -> samples in [-1,1] and the sample rate.
fn read_wav(path: &std::path::Path) -> Option<(Vec<f32>, u32)> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return None;
    }
    let rate = u32::from_le_bytes([b[24], b[25], b[26], b[27]]);
    let (chans, bits) = (u16::from_le_bytes([b[22], b[23]]), u16::from_le_bytes([b[34], b[35]]));
    if chans != 1 || bits != 16 {
        return None;
    }
    let at = b.windows(4).position(|w| w == b"data")? + 8;
    Some((b[at..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(), rate))
}

/// Linear-interpolation resample to RATE (features() and the mel bank assume RATE).
fn resample(x: &[f32], from: u32) -> Vec<f32> {
    let n = (x.len() as f64 * RATE as f64 / from as f64) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 * from as f64 / RATE as f64;
            let (j, f) = (t as usize, (t - t.floor()) as f32);
            let a = x[j.min(x.len() - 1)];
            a + (x[(j + 1).min(x.len() - 1)] - a) * f
        })
        .collect()
}

/// Google Speech Commands v2: real voices saying "zero".."nine" (extracted to datasets/speech_commands/).
/// Official speaker-disjoint split: testing_list -> "exam:", validation_list -> "val:", the rest -> "train:".
/// Group = split prefix + speaker id (the filename part before "_nohash_").
pub fn load_speech_commands(grade: &Grade, seed: u64) -> Vec<Sample> {
    const WORDS: [&str; 10] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("datasets/speech_commands");
    let list = |f: &str| -> std::collections::HashSet<String> {
        std::fs::read_to_string(root.join(f)).unwrap_or_else(|e| panic!("{f}: {e}")).lines().map(String::from).collect()
    };
    let (test, val) = (list("testing_list.txt"), list("validation_list.txt"));
    let bank = mel_bank();
    let mut jobs: Vec<(usize, String, &str)> = Vec::new(); // (class, relative path, split)
    for (c, w) in WORDS.iter().enumerate() {
        let mut files: Vec<String> = std::fs::read_dir(root.join(w)).unwrap_or_else(|e| panic!("{w}: {e}")).flatten().map(|e| format!("{w}/{}", e.file_name().to_string_lossy())).collect();
        files.sort(); // read_dir order is filesystem-dependent; sort so seeds reproduce
        let mut r = crate::model::Rng::new(seed ^ (c as u64 + 0x5C));
        for i in (1..files.len()).rev() {
            files.swap(i, r.below(i + 1));
        }
        let (mut ntr, mut nte) = (0, 0);
        for f in files {
            let split = if test.contains(&f) { "exam" } else if val.contains(&f) { "val" } else { "train" };
            let cap = if split == "exam" { SC_TEST_PER_CLASS } else { SC_TRAIN_PER_CLASS };
            let n = if split == "exam" { &mut nte } else { &mut ntr };
            if *n < cap {
                *n += 1;
                jobs.push((c, f, split));
            }
        }
    }
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let chunk = jobs.len().div_ceil(threads);
    std::thread::scope(|sc| {
        let hs: Vec<_> = jobs
            .chunks(chunk)
            .map(|part| {
                let (bank, root) = (&bank, &root);
                sc.spawn(move || {
                    part.iter()
                        .filter_map(|(c, f, split)| {
                            let (x, rate) = read_wav(&root.join(f))?;
                            let speaker = f.split('/').nth(1)?.split("_nohash_").next()?;
                            Some(Sample { px: features(&resample(&x, rate), bank)?, label: grade.first_label + c, group: format!("{split}:{speaker}") })
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn espeak_synth_bytes_repeat() {
        let mut diff = Vec::new();
        for acc in ACCENTS {
            for spk in ["f2", "f3", "m1"] {
                let v = format!("{acc}+{spk}");
                let (x, y) = (synth(&v, "A").unwrap(), synth(&v, "A").unwrap());
                if x != y {
                    diff.push(format!("{v}: len {} vs {}", x.len(), y.len()));
                }
            }
        }
        println!("synth differs for: {diff:?}");
        // Same voices, synthesized concurrently (as load() does).
        let voices: Vec<String> = ACCENTS.iter().flat_map(|a| ["f2", "f3", "f5", "m1"].map(|s| format!("{a}+{s}"))).collect();
        let seq: Vec<Vec<f32>> = voices.iter().map(|v| synth(v, "A").unwrap()).collect();
        let par: Vec<Vec<f32>> = std::thread::scope(|sc| {
            let hs: Vec<_> = voices.iter().map(|v| sc.spawn(move || synth(v, "A").unwrap())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let bad: Vec<String> = voices.iter().zip(seq.iter().zip(&par)).filter(|(_, (a, b))| a != b).map(|(v, (a, b))| format!("{v}: {} vs {}", a.len(), b.len())).collect();
        println!("parallel vs sequential differs for {} of {}: {bad:?}", bad.len(), voices.len());
    }

    /// Synthesis must be reproducible: two loads give the same clips. cargo test --release -- --ignored espeak --nocapture
    #[test]
    #[ignore]
    fn espeak_loads_are_reproducible() {
        let g = &crate::data::grades()[0];
        let (a, b) = (load(g), load(g));
        let expected = g.chars.len() * ACCENTS.len() * SPEAKERS.len();
        println!("clips: {} and {} of {expected}", a.len(), b.len());
        assert_eq!(a.len(), b.len());
        let bad: Vec<String> = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.px != y.px || x.label != y.label || x.group != y.group)
            .map(|(x, y)| format!("{}:{}/{}:{} maxdiff {:.4}", x.group, x.label, y.group, y.label, x.px.iter().zip(&y.px).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max)))
            .collect();
        println!("differing clips: {} (first: {:?})", bad.len(), &bad[..bad.len().min(6)]);
        // Locate the first differing index, rebuild its job, and recompute sequentially.
        let jobs: Vec<(usize, &str, &str)> = g.chars.iter().enumerate().flat_map(|(i, _)| ACCENTS.iter().flat_map(move |a| SPEAKERS.iter().map(move |s| (i, *a, *s)))).collect();
        if let Some(t) = (0..a.len()).find(|&t| a[t].px != b[t].px) {
            let (i, acc, spk) = jobs[t];
            let bank = mel_bank();
            let f1 = features(&synth(&format!("{acc}+{spk}"), &g.chars[i].to_string()).unwrap(), &bank).unwrap();
            println!("first diff at {t}: job ({i},{acc},{spk}); load groups {} / {}; sequential equals a: {}, equals b: {}", a[t].group, b[t].group, f1 == a[t].px, f1 == b[t].px);
        }
        assert!(bad.is_empty(), "same clips, same features");
    }

    /// Needs datasets/speech_commands: cargo test --release -- --ignored speech_commands --nocapture
    #[test]
    #[ignore]
    fn speech_commands_loads_split_by_speaker() {
        let v = load_speech_commands(&crate::data::grades()[1], 0);
        let count = |p: &str| v.iter().filter(|s| s.group.starts_with(p)).count();
        println!("clips: train {} val {} exam {}", count("train:"), count("val:"), count("exam:"));
        assert!(count("exam:") > 3000 && count("train:") + count("val:") > 4000);
        let spk = |p: &str| v.iter().filter(|s| s.group.starts_with(p)).map(|s| s.group.split(':').nth(1).unwrap()).collect::<std::collections::HashSet<_>>();
        assert!(spk("exam:").is_disjoint(&spk("train:")), "official split must be speaker-disjoint");
        assert!(v.iter().all(|s| (26..36).contains(&s.label) && s.px.len() == DIM));
    }

    #[test]
    fn resample_keeps_endpoints_and_length_ratio() {
        let x: Vec<f32> = (0..1600).map(|i| i as f32 / 1600.0).collect();
        let y = resample(&x, 16000);
        assert_eq!(y.len(), (1600.0 * RATE / 16000.0) as usize);
        assert!((y[0] - x[0]).abs() < 1e-6 && (y[y.len() - 1] - x[x.len() - 1]).abs() < 2e-3);
    }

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
