# Shared environment for Explorer jobs. Authors: Atharva Keskar, Romit Basak, Darshan Kedari. CS 7170 Advanced Perception.
export KF_ROOT=${KF_ROOT:-/scratch/basak.r/keyframe}   # a teammate's own data root when set
export PY=$KF_ROOT/env/venv/bin/python
export HF_HOME=$KF_ROOT/hf
export HF_HUB_OFFLINE=1          # compute nodes may lack internet: weights are downloaded on a login node first
export TRANSFORMERS_OFFLINE=1
module load python/3.13.5 2>/dev/null
module load cuda/12.1.1 2>/dev/null
export RUSTUP_HOME=$KF_ROOT/rust/rustup CARGO_HOME=$KF_ROOT/rust/cargo   # Rust toolchain for the keyframe memory
# KF_CODE picks the code folder, so several branches can run side by side (code, code_thr, code_bias, ...)
export KF_CODE=${KF_CODE:-$KF_ROOT/code}
export KF_MEM_BIN=$KF_CODE/memory/target/release/kfmem
