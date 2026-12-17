# Reference model for a single photo

Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · December 14, 2026

The [photo demo](../../README.md#run-detection-on-a-photo) runs the same image through four checkpoints, one from the end of each task. We used the reference settings (K=256, q=16, seed 0) listed in [metrics.csv](metrics.csv). All four checkpoints use the same projection and objectness model.

- [Task 1](kf/main/state1.kfm), [Task 2](kf/main/state2.kfm), [Task 3](kf/main/state3.kfm), [Task 4](kf/main/state4.kfm) hold the consolidated class models.
- [kf/object_space.npz](kf/object_space.npz) holds the shared centering vector, PCA projection and residual variance parameters.
- [objectness.npz](objectness.npz) holds the shared ranker normalization and coefficients.
- [metrics.csv](metrics.csv) supplies the calibrated threshold, scale and NMS settings for each task. The demo uses α = 0.5.

The model files are binary parameters, with no raw example rows or per-member coefficients. The demo uses the public SAM and DINOv2 weights downloaded separately. Use a different output directory for each photo to preserve prior runs.
