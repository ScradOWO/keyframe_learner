//! keyframe: a continual learner with codec-style keyframe memory. The binary (src/main.rs) runs the
//! grade experiments; other crates (e.g. agent/) reuse these modules.

pub mod audio;
pub mod baseline;
pub mod concept;
pub mod data;
pub mod emnist;
pub mod manifold;
pub mod encoder;
pub mod model;
