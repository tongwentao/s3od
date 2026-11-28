# S3OD-Synth → USOD10K (RGB)

This experiment is isolated from the original S3OD training pipeline and from TWTNet.

## Data

Uses the existing `/home/twt/dataset/USOD10K/{TR,VAL,TE}/{RGB,GT}` split. RGB/GT are paired by stem. Grayscale GT values are retained as soft labels in `[0, 1]` during training; evaluation binarizes at `0.5`.

## Model and optimization

- Official S3OD DINOv3 ViT-B/16 + DPT + 3-mask head + IoU head.
- Initialize every parameter from `/home/twt/pretrained_weights/s3od-synth/s3od.pt` with strict state-dict loading.
- Full fine-tuning; no frozen encoder and no feature caching.
- RGB only; no pseudo-depth branch.
- 512 square letterbox input, batch 2, accumulation 2, FP32, TF32 disabled.
- AdamW: encoder LR `1e-5`, DPT/head LR `1e-4`, weight decay `0.05`.
- Five-epoch linear warmup followed by cosine decay.
- cuDNN autotuning disabled for fixed-size inputs; FP32 and TF32 disabled.
- Official Best-of-3 mask assignment and relaxed all-mask regularization.

The official `FocalLoss` implementation calls `binary_cross_entropy_with_logits`; the adaptation therefore feeds it raw mask logits (`add_sigmoid=False`). The IoU and IoU-score losses receive sigmoid probabilities. This corrects the official config/default combination that would otherwise apply sigmoid before a logits-based focal loss.

## Commands

Run from `synth_sod` with the existing `dinov3` environment:

```bash
python -m usod10k.experiment smoke
python -m usod10k.experiment zero-shot
python -m usod10k.experiment train
python -m usod10k.experiment final-eval
```

The best checkpoint is selected by validation S-measure and saved as `best.pth` (model weights plus small metadata only). The TE split is only touched by `final-eval`, after model selection.

## Outputs

Results are written to `experiments/USOD10K_S3OD-Synth_RGB/`:

- `zero_shot/val_metrics.json` and `zero_shot/visualizations/val/`: pre-finetuning baseline.
- `training_history.jsonl`: one record per completed epoch.
- `best.pth`: best validation-S-measure model checkpoint.
- `final/val_metrics.json` and `final/te_metrics.json`: post-training evaluation.
