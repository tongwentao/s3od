# Latest role-conditioned S3OD implementation

This branch contains the latest role-conditioned S3OD code used in the local experiments. It supports SigLIP2 role vectors, role-specific mask heads, decoder and last-N DINOv3 block unfreezing, role-weighted losses, sample-weighted weak supervision, R2-only fine-tuning, and per-role error/calibration analysis.

The best independently checked local result remains MAE `0.03732442327392554` on seven fixed validation images and 28 role masks. The latest weak-supervision attempt used 117 training images and produced MAE `0.037390050877417834`, so it was not selected as the best checkpoint. Large checkpoints and local datasets are deliberately excluded from Git.
