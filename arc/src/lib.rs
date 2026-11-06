//! ARC-AGI-1 foundation: grid type, task loader, dataset stats.
//! The program search lives in `dsl`.

pub mod dsl;
pub mod library;

use serde_json::Value;
use std::path::Path;

/// Row-major grid of colors 0..=9. ARC grids are 1..=30 on each side.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Grid {
    pub h: usize,
    pub w: usize,
    pub c: Vec<u8>,
}

impl Grid {
    pub fn new(h: usize, w: usize, fill: u8) -> Grid {
        Grid { h, w, c: vec![fill; h * w] }
    }
    pub fn get(&self, r: usize, c: usize) -> u8 {
        self.c[r * self.w + c]
    }
    pub fn set(&mut self, r: usize, c: usize, v: u8) {
        self.c[r * self.w + c] = v;
    }
    /// Build from rows; panics on ragged input (for tests and literals).
    pub fn from_rows(rows: &[&[u8]]) -> Grid {
        let w = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == w));
        Grid { h: rows.len(), w, c: rows.concat() }
    }
}

pub struct Task {
    pub id: String,
    pub train: Vec<(Grid, Grid)>,
    pub test: Vec<(Grid, Grid)>,
}

fn parse_grid(v: &Value) -> Result<Grid, String> {
    let rows = v.as_array().ok_or("grid is not an array")?;
    let h = rows.len();
    if h == 0 || h > 30 {
        return Err(format!("bad grid height {h}"));
    }
    let mut c = Vec::new();
    let mut w = 0;
    for (i, row) in rows.iter().enumerate() {
        let row = row.as_array().ok_or("row is not an array")?;
        if i == 0 {
            w = row.len();
            if w == 0 || w > 30 {
                return Err(format!("bad grid width {w}"));
            }
        } else if row.len() != w {
            return Err("ragged grid".into());
        }
        for x in row {
            match x.as_u64() {
                Some(v) if v <= 9 => c.push(v as u8),
                _ => return Err(format!("bad cell {x}")),
            }
        }
    }
    Ok(Grid { h, w, c })
}

fn parse_pairs(v: &Value, key: &str) -> Result<Vec<(Grid, Grid)>, String> {
    let arr = v.get(key).and_then(Value::as_array).ok_or(format!("missing {key}"))?;
    arr.iter()
        .map(|p| {
            let i = parse_grid(p.get("input").ok_or("missing input")?)?;
            let o = parse_grid(p.get("output").ok_or("missing output")?)?;
            Ok((i, o))
        })
        .collect()
}

/// Parse one task JSON. Data is untrusted: every shape and value is validated.
pub fn parse_task(id: &str, json: &str) -> Result<Task, String> {
    let v: Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let train = parse_pairs(&v, "train")?;
    let test = parse_pairs(&v, "test")?;
    if train.is_empty() || test.is_empty() {
        return Err("empty train or test".into());
    }
    Ok(Task { id: id.to_string(), train, test })
}

/// Load every `*.json` in a directory, sorted by file name.
pub fn load_dir(dir: &Path) -> Result<Vec<Task>, String> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    paths
        .iter()
        .map(|p| {
            let id = p.file_stem().unwrap().to_string_lossy();
            let s = std::fs::read_to_string(p).map_err(|e| e.to_string())?;
            parse_task(&id, &s).map_err(|e| format!("{id}: {e}"))
        })
        .collect()
}

/// Print dataset statistics.
pub fn print_stats(tasks: &[Task]) {
    let same = tasks
        .iter()
        .filter(|t| t.train.iter().chain(&t.test).all(|(i, o)| (i.h, i.w) == (o.h, o.w)))
        .count();
    // Size buckets by the longer side, over every input and output grid.
    let mut buckets = [0usize; 6];
    let mut ntest = std::collections::BTreeMap::new();
    for t in tasks {
        for (i, o) in t.train.iter().chain(&t.test) {
            for g in [i, o] {
                buckets[(g.h.max(g.w) - 1) / 5] += 1;
            }
        }
        *ntest.entry(t.test.len()).or_insert(0) += 1;
    }
    println!("tasks: {}", tasks.len());
    println!("output size == input size (all pairs): {same} / {}", tasks.len());
    let total: usize = buckets.iter().sum();
    println!("grid size distribution (longer side), {total} grids:");
    for (k, n) in buckets.iter().enumerate() {
        println!("  {:>2}-{:<2}: {n:>5} ({:.1}%)", k * 5 + 1, k * 5 + 5, 100.0 * *n as f64 / total as f64);
    }
    println!("test inputs per task: {ntest:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inline_task() {
        let j = r#"{"train":[{"input":[[1,2],[3,4]],"output":[[4,3],[2,1]]}],
                    "test":[{"input":[[0]],"output":[[0]]},{"input":[[5,6,7]],"output":[[7,6,5]]}]}"#;
        let t = parse_task("x", j).unwrap();
        assert_eq!(t.train.len(), 1);
        assert_eq!(t.test.len(), 2);
        assert_eq!(t.train[0].0, Grid::from_rows(&[&[1, 2], &[3, 4]]));
        assert_eq!((t.test[1].1.h, t.test[1].1.w), (1, 3));
    }

    #[test]
    fn rejects_bad_data() {
        let bad = [
            r#"{"train":[{"input":[[1,2],[3]],"output":[[1]]}],"test":[{"input":[[1]],"output":[[1]]}]}"#,
            r#"{"train":[{"input":[[10]],"output":[[1]]}],"test":[{"input":[[1]],"output":[[1]]}]}"#,
            r#"{"train":[{"input":[[-1]],"output":[[1]]}],"test":[{"input":[[1]],"output":[[1]]}]}"#,
            r#"{"train":[],"test":[{"input":[[1]],"output":[[1]]}]}"#,
            r#"{"train":[{"input":[],"output":[[1]]}],"test":[{"input":[[1]],"output":[[1]]}]}"#,
        ];
        for j in bad {
            assert!(parse_task("x", j).is_err(), "{j}");
        }
    }
}
