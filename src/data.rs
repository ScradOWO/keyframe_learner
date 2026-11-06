//! Grade data: glyphs rendered from system fonts, split by font family so exams use unseen fonts.

use ab_glyph::{Font, FontVec, PxScale, point};
use std::process::Command;

pub const SIDE: usize = 28;
pub const PIXELS: usize = SIDE * SIDE;

pub struct Sample {
    pub px: Vec<f32>,
    pub label: usize,
    pub group: String,
}

/// A grade: the symbols taught, with label ids starting at `first_label`.
pub struct Grade {
    pub name: &'static str,
    pub chars: Vec<char>,
    pub first_label: usize,
}

pub fn grades() -> Vec<Grade> {
    vec![
        Grade { name: "letters", chars: ('A'..='Z').collect(), first_label: 0 },
        Grade { name: "digits", chars: ('0'..='9').collect(), first_label: 26 },
    ]
}

/// (group, path) for every Latin outline font, system and downloaded. Group = family's first word, so styles and
/// relatives of one family (Fira, Fira Sans, Fira Code) never straddle splits.
fn font_files() -> Vec<(String, String)> {
    let out = Command::new("fc-list")
        .args([":lang=en", "--format", "%{family[0]}|%{file}\n"])
        .output()
        .expect("fc-list not found");
    let skip = ["nerd", "emoji", "math", "symbol", "cjk", "icon", "awesome", "pomodoro", "outline"];
    let mut v: Vec<(String, String)> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once('|'))
        .filter(|(fam, f)| {
            let lf = fam.to_lowercase();
            (f.ends_with(".ttf") || f.ends_with(".otf") || f.ends_with(".ttc")) && !skip.iter().any(|s| lf.contains(s))
        })
        .map(|(fam, f)| {
            let first = fam.split_whitespace().next().unwrap_or(fam).to_lowercase();
            // DejaVu is derived from Bitstream Vera: same group, or exams would leak near-identical glyphs.
            let g = if first == "bitstream" { "dejavu".to_string() } else { first };
            (g, f.to_string())
        })
        .collect();
    // Downloaded fonts (scripts/fetch_fonts.py): fonts/<category>__<id>.ttf, grouped by the id's first word.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fonts");
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(id) = name.strip_suffix(".ttf").and_then(|n| n.split_once("__")).map(|(_, id)| id.to_string()) else { continue };
            let first = id.split('-').next().unwrap_or(&id).to_string();
            v.push((if first == "bitstream" { "dejavu".into() } else { first }, e.path().to_string_lossy().into_owned()));
        }
    }
    v.sort();
    v.dedup();
    v
}

/// Render `ch` MNIST-style: fit in a 20x20 box, centered in 28x28, values in [0,1].
pub fn render(font: &FontVec, ch: char) -> Option<Vec<f32>> {
    let id = font.glyph_id(ch);
    if id.0 == 0 {
        return None;
    }
    let og = font.outline_glyph(id.with_scale_and_position(PxScale::from(64.0), point(0.0, 0.0)))?;
    let b = og.px_bounds();
    let (w, h) = (b.width() as usize, b.height() as usize);
    if w < 2 || h < 2 {
        return None;
    }
    let mut canvas = vec![0f32; w * h];
    og.draw(|x, y, c| {
        let (x, y) = (x as usize, y as usize);
        if x < w && y < h {
            canvas[y * w + x] = c;
        }
    });
    let s = 20.0 / w.max(h) as f32;
    let (nw, nh) = (((w as f32 * s).round() as usize).clamp(1, 20), ((h as f32 * s).round() as usize).clamp(1, 20));
    let (mut acc, mut cnt) = (vec![0f32; nw * nh], vec![0f32; nw * nh]);
    for sy in 0..h {
        for sx in 0..w {
            let t = ((sy as f32 * s) as usize).min(nh - 1) * nw + ((sx as f32 * s) as usize).min(nw - 1);
            acc[t] += canvas[sy * w + sx];
            cnt[t] += 1.0;
        }
    }
    let (ox, oy) = ((SIDE - nw) / 2, (SIDE - nh) / 2);
    let mut out = vec![0f32; PIXELS];
    for y in 0..nh {
        for x in 0..nw {
            out[(y + oy) * SIDE + x + ox] = acc[y * nw + x] / cnt[y * nw + x].max(1.0);
        }
    }
    Some(out)
}

/// Samples for one grade from every font, plus the sorted list of groups seen.
pub fn load(grade: &Grade) -> Vec<Sample> {
    let mut v = Vec::new();
    for (group, path) in font_files() {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(font) = FontVec::try_from_vec_and_index(bytes, 0) else { continue };
        for (i, &ch) in grade.chars.iter().enumerate() {
            if let Some(px) = render(&font, ch) {
                v.push(Sample { px, label: grade.first_label + i, group: group.clone() });
            }
        }
    }
    v
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Split {
    Train,
    /// For tuning settings. Never used to report results.
    Val,
    /// Reported results only. Never used to choose settings.
    Exam,
}

/// Whole groups (font families, speakers) go to one split: sorted index i -> i%4==1 exam, i%4==3 val, else train.
/// A group named "train:...", "val:..." or "exam:..." has a fixed split instead (official benchmark splits).
pub fn split_of(groups: &[String], g: &str) -> Split {
    if let Some((p, _)) = g.split_once(':') {
        match p {
            "train" => return Split::Train,
            "val" => return Split::Val,
            "exam" => return Split::Exam,
            _ => {}
        }
    }
    match groups.iter().position(|x| x == g).map(|i| i % 4) {
        Some(1) => Split::Exam,
        Some(3) => Split::Val,
        _ => Split::Train,
    }
}
