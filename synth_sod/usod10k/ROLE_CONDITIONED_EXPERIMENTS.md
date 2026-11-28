# Role-conditioned S3OD experiments

The role-conditioned experiment uses four fixed SigLIP2 text embeddings for R0–R3 and trains a mask adapter on the approved four-role dataset. The dataset is image-disjoint between train and validation; the current fixed validation set contains seven images and 28 role masks.

The best checked configuration uses 768px letterbox inputs, role-specific mask heads initialized from the S3OD multi-mask head, the DPT decoder plus the final DINOv3 block unfrozen, no augmentation, and MAE-selected checkpoints. Its independently re-evaluated validation MAE is `0.03732442327392554`.

The implementation is in `role_conditioned_experiment.py`; `evaluate_role_conditioned.py` reproduces the independent comparison. Large checkpoints and local datasets remain outside Git. The exact result metadata is in `reports/role_conditioned_best_mae_0p0373.json`.

The current implementation also contains optional weak-supervision and role-error analysis paths. The latest checked weak-supervision attempt used 117 training images and produced MAE `0.037390050877417834`, so the 768px role-specific-head checkpoint remains the preferred result.
