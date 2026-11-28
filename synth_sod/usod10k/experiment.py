from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "s3od"))
sys.path.insert(0, str(REPO_ROOT / "synth_sod"))

from s3od.model import DPTSegmentation
from model_training.loss import FocalLoss, IoULoss, LossComponent, MaskLossHandler
from model_training.metrics import EvaluationMetrics
from usod10k.dataset import USOD10KDataset


DEFAULT_ROOT = "/home/twt/dataset/USOD10K"
DEFAULT_PRETRAINED = "/home/twt/pretrained_weights/s3od-synth/s3od.pt"
DEFAULT_OUTPUT = str(REPO_ROOT / "experiments" / "USOD10K_S3OD-Synth_RGB")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Fixed 512x512 inputs do not benefit enough from cuDNN autotuning to
    # justify its very expensive first-pass search/workspace allocation.
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def remap_official_state_dict(state_dict: Dict[str, torch.Tensor], model: nn.Module) -> Dict[str, torch.Tensor]:
    model_keys = set(model.state_dict().keys())
    remapped = {}
    for key, value in state_dict.items():
        new_key = key
        candidate = "encoder.model." + key[len("encoder."):]
        if key.startswith("encoder.layer.") and candidate in model_keys:
            new_key = candidate
        remapped[new_key] = value
    return remapped


def build_model(checkpoint_path: str, device: torch.device) -> DPTSegmentation:
    model = DPTSegmentation(
        num_classes=1,
        num_outputs=3,
        encoder_name="dinov3_base",
        features=256,
        use_bn=True,
        use_clstoken=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "state_dict" not in checkpoint:
        raise RuntimeError("Expected S3OD checkpoint to contain a 'state_dict' entry")
    state_dict = remap_official_state_dict(checkpoint["state_dict"], model)
    model.load_state_dict(state_dict, strict=True)
    model.requires_grad_(True)
    model.to(device)
    return model


def make_loss_handler() -> MaskLossHandler:
    # Preserve S3OD's Best-of-3 assignment and relaxed all-mask regularization.
    # The official FocalLoss uses BCEWithLogits, so it must receive logits (no sigmoid).
    # IoU and IoU-score losses operate on probabilities and therefore do receive sigmoid.
    components = [
        LossComponent(
            name="focal_loss", weight=20.0, target_key="masks", output_key="pred_masks",
            loss=FocalLoss(reduction="none"), add_sigmoid=False,
        ),
        LossComponent(
            name="iou_loss", weight=1.0, target_key="masks", output_key="pred_masks",
            loss=IoULoss(smooth=1e-6, reduction="none"), add_sigmoid=True,
        ),
        LossComponent(
            name="mse_ious_loss", weight=0.05, target_key="gt_ious", output_key="pred_iou",
            loss=nn.MSELoss(), add_sigmoid=True,
        ),
    ]
    return MaskLossHandler(components, full_mask_lambda=0.1, decay_rate=0.2)


def compute_s3od_loss(
    outputs: Dict[str, torch.Tensor], target_masks: torch.Tensor, epoch: int, handler: MaskLossHandler
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    loss, loss_parts = handler.compute_multi_mask_losses(outputs["pred_masks"], target_masks, epoch)
    targets = {"masks": target_masks, **loss_parts}
    for component in handler.aux_components:
        output = outputs[component.output_key]
        target = targets[component.target_key]
        if component.add_sigmoid:
            output = torch.sigmoid(output)
        aux_loss = component.loss(output, target)
        loss = loss + component.weight * aux_loss
        loss_parts[component.name] = aux_loss
    return loss, loss_parts


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(
    root: str, split: str, image_size: int, batch_size: int, workers: int, seed: int, augment: bool
) -> DataLoader:
    dataset = USOD10KDataset(root, split, image_size=image_size, augment=augment)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split.upper() == "TR"),
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )


def restore_to_original(mask: torch.Tensor, meta: Dict[str, torch.Tensor], index: int) -> torch.Tensor:
    resized_h = int(meta["resized_h"][index])
    resized_w = int(meta["resized_w"][index])
    pad_top = int(meta["pad_top"][index])
    pad_left = int(meta["pad_left"][index])
    original_h = int(meta["original_h"][index])
    original_w = int(meta["original_w"][index])
    cropped = mask[pad_top:pad_top + resized_h, pad_left:pad_left + resized_w]
    restored = F.interpolate(
        cropped[None, None], size=(original_h, original_w), mode="bilinear",
        align_corners=False, antialias=True,
    )[0, 0]
    return restored.clamp_(0.0, 1.0)


def batch_predictions(
    model: nn.Module, batch: Dict[str, object], device: torch.device
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
    images = batch["images"].to(device, non_blocking=True)
    outputs = model(images)
    masks = torch.sigmoid(outputs["pred_masks"])
    scores = torch.sigmoid(outputs["pred_iou"])
    selected = scores.argmax(dim=1)
    restored_masks: List[torch.Tensor] = []
    restored_all: List[torch.Tensor] = []
    for i in range(images.shape[0]):
        all_i = torch.stack([restore_to_original(masks[i, j], batch["meta"], i) for j in range(masks.shape[1])])
        restored_all.append(all_i)
        restored_masks.append(all_i[int(selected[i])])
    return restored_masks, restored_all, scores


@torch.no_grad()
def validate_fast(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    sm_counter = EvaluationMetrics(device=str(device), sm_only=True)
    dice_values: List[float] = []
    iou_values: List[float] = []
    mae_values: List[float] = []
    selected_ious: List[float] = []
    oracle_ious: List[float] = []
    head_oracle_matches = 0
    total = 0
    selection_counts = np.zeros(3, dtype=np.int64)
    for batch in tqdm(loader, desc="Validation", leave=False):
        pred_masks, all_masks, scores = batch_predictions(model, batch, device)
        original_masks = batch["original_masks"]
        selected = scores.argmax(dim=1).cpu().numpy()
        selection_counts += np.bincount(selected, minlength=3)
        for i, pred in enumerate(pred_masks):
            gt = (original_masks[i].to(device, non_blocking=True) >= 0.5).float()
            pred = pred.to(device)
            pred_bin = (pred >= 0.5).float()
            intersection = (pred_bin * gt).sum()
            union = pred_bin.sum() + gt.sum() - intersection
            dice = (2.0 * intersection + 1e-8) / (pred_bin.sum() + gt.sum() + 1e-8)
            iou = (intersection + 1e-8) / (union + 1e-8)
            dice_values.append(float(dice.item()))
            iou_values.append(float(iou.item()))
            mae_values.append(float(torch.abs(pred - gt).mean().item()))
            selected_ious.append(float(iou.item()))
            sm_counter.step(pred, gt.clone())

            candidate_ious = []
            for candidate in all_masks[i]:
                candidate_bin = (candidate.to(device) >= 0.5).float()
                inter = (candidate_bin * gt).sum()
                uni = candidate_bin.sum() + gt.sum() - inter
                candidate_ious.append(float(((inter + 1e-8) / (uni + 1e-8)).item()))
            oracle_idx = int(np.argmax(candidate_ious))
            oracle_ious.append(candidate_ious[oracle_idx])
            head_oracle_matches += int(int(selected[i]) == oracle_idx)
            total += 1
    result = sm_counter.compute_metrics()
    result.update({
        "Dice": float(np.mean(dice_values)),
        "IoU": float(np.mean(iou_values)),
        "MAE": float(np.mean(mae_values)),
        "selected_mask_IoU": float(np.mean(selected_ious)),
        "oracle_mask_IoU": float(np.mean(oracle_ious)),
        "IoU_head_oracle_agreement": float(head_oracle_matches / max(total, 1)),
        "mask_selection_frequency": (selection_counts / max(total, 1)).tolist(),
    })
    return {k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in result.items()}


def save_visualization(
    root: str, split: str, filename: str, gt: np.ndarray, masks: np.ndarray, selected_idx: int, out_dir: Path
) -> None:
    image_path = Path(root) / split / "RGB" / filename
    with Image.open(image_path) as im:
        image = im.convert("RGB")
    panels = [image, Image.fromarray(np.uint8(np.clip(gt, 0, 1) * 255)).convert("RGB")]
    for mask in masks:
        panels.append(Image.fromarray(np.uint8(np.clip(mask, 0, 1) * 255)).convert("RGB"))
    labels = ["RGB", "GT", "Mask 1", "Mask 2", "Mask 3"]
    w, h = image.size
    canvas = Image.new("RGB", (w * len(panels), h + 26), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (panel, label) in enumerate(zip(panels, labels)):
        canvas.paste(panel, (idx * w, 26))
        if label == f"Mask {selected_idx + 1}":
            label += " (selected)"
        draw.text((idx * w + 5, 5), label, fill=(0, 0, 0))
    canvas.save(out_dir / f"{Path(filename).stem}.png")


@torch.no_grad()
def evaluate_full(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    root: str,
    split: str,
    output_dir: Path,
    viz_limit: int = 24,
) -> Dict[str, object]:
    model.eval()
    metric_counter = EvaluationMetrics(device=str(device), sm_only=False)
    dice_values: List[float] = []
    iou_values: List[float] = []
    oracle_ious: List[float] = []
    selected_ious: List[float] = []
    score_values: List[float] = []
    actual_iou_values: List[float] = []
    pairwise_ious: List[float] = []
    selection_counts = np.zeros(3, dtype=np.int64)
    oracle_counts = np.zeros(3, dtype=np.int64)
    head_oracle_matches = 0
    viz_dir = output_dir / "visualizations" / split.lower()
    viz_dir.mkdir(parents=True, exist_ok=True)
    total = 0

    for batch in tqdm(loader, desc=f"Full evaluation {split}"):
        pred_masks, all_masks, scores = batch_predictions(model, batch, device)
        scores_np = scores.detach().cpu().numpy()
        selected_indices = scores.argmax(dim=1).detach().cpu().numpy()
        selection_counts += np.bincount(selected_indices, minlength=3)
        filenames = batch["filename"]
        original_masks = batch["original_masks"]

        for i, pred in enumerate(pred_masks):
            gt_soft = original_masks[i].to(device, non_blocking=True)
            gt = (gt_soft >= 0.5).float()
            pred = pred.to(device)
            metric_counter.step(pred, gt.clone())
            pred_bin = (pred >= 0.5).float()
            inter = (pred_bin * gt).sum()
            union = pred_bin.sum() + gt.sum() - inter
            dice_values.append(float(((2 * inter + 1e-8) / (pred_bin.sum() + gt.sum() + 1e-8)).item()))
            selected_iou = float(((inter + 1e-8) / (union + 1e-8)).item())
            iou_values.append(selected_iou)
            selected_ious.append(selected_iou)

            candidate_ious = []
            candidate_np = []
            for candidate in all_masks[i]:
                candidate = candidate.to(device)
                candidate_bin = (candidate >= 0.5).float()
                ci = (candidate_bin * gt).sum()
                cu = candidate_bin.sum() + gt.sum() - ci
                candidate_ious.append(float(((ci + 1e-8) / (cu + 1e-8)).item()))
                candidate_np.append(candidate.detach().cpu().numpy())
            oracle_idx = int(np.argmax(candidate_ious))
            oracle_counts[oracle_idx] += 1
            oracle_ious.append(candidate_ious[oracle_idx])
            head_idx = int(selected_indices[i])
            head_oracle_matches += int(head_idx == oracle_idx)
            score_values.extend(scores_np[i].astype(float).tolist())
            actual_iou_values.extend(candidate_ious)
            for a, b in ((0, 1), (0, 2), (1, 2)):
                ma = candidate_np[a] >= 0.5
                mb = candidate_np[b] >= 0.5
                pair_inter = np.logical_and(ma, mb).sum()
                pair_union = np.logical_or(ma, mb).sum()
                pairwise_ious.append(float(pair_inter / pair_union) if pair_union else 1.0)

            if total < viz_limit:
                save_visualization(
                    root, split, filenames[i], gt_soft.detach().cpu().numpy(),
                    np.stack(candidate_np), head_idx, viz_dir,
                )
            total += 1

    metrics = metric_counter.compute_metrics()
    if metric_counter.emeasure.changeable_ems:
        em_curve = np.mean(np.stack(metric_counter.emeasure.changeable_ems), axis=0)
        metrics["maxE"] = float(np.max(em_curve))
    metrics.update({
        "Dice": float(np.mean(dice_values)),
        "IoU": float(np.mean(iou_values)),
        "selected_mask_IoU": float(np.mean(selected_ious)),
        "oracle_mask_IoU": float(np.mean(oracle_ious)),
        "IoU_head_oracle_agreement": float(head_oracle_matches / max(total, 1)),
        "mask_selection_frequency": (selection_counts / max(total, 1)).tolist(),
        "oracle_selection_frequency": (oracle_counts / max(total, 1)).tolist(),
        "mean_pairwise_mask_IoU": float(np.mean(pairwise_ious)),
        "IoU_score_MAE": float(np.mean(np.abs(np.asarray(score_values) - np.asarray(actual_iou_values)))),
        "IoU_score_Pearson": float(np.corrcoef(score_values, actual_iou_values)[0, 1])
        if len(score_values) > 1 and np.std(score_values) > 0 and np.std(actual_iou_values) > 0 else None,
        "num_images": int(total),
    })
    result = {k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in metrics.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{split.lower()}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def atomic_save_checkpoint(path: Path, model: nn.Module, epoch: int, metrics: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_metrics": metrics}, tmp)
    os.replace(tmp, path)


def run_smoke(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.pretrained, device)
    train_loader = make_loader(args.root, "TR", args.image_size, args.batch_size, args.workers, args.seed, True)
    batch = next(iter(train_loader))
    images = batch["images"].to(device)
    masks = batch["masks"].to(device)
    handler = make_loss_handler()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr_encoder},
            {"params": model.seg_head.parameters(), "lr": args.lr_head},
        ], weight_decay=0.05, betas=(0.9, 0.999), eps=1e-8,
    )
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.time()
    outputs = model(images)
    loss, parts = compute_s3od_loss(outputs, masks, 0, handler)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite smoke-test loss: {loss.item()}")
    loss.backward()
    encoder_grad_tensors = [p.grad.detach().abs().sum() for p in model.encoder.parameters() if p.grad is not None]
    head_grad_tensors = [p.grad.detach().abs().sum() for p in model.seg_head.parameters() if p.grad is not None]
    encoder_grad = float(torch.stack(encoder_grad_tensors).sum().item())
    head_grad = float(torch.stack(head_grad_tensors).sum().item())
    optimizer.step()
    torch.cuda.synchronize(device)
    print(json.dumps({
        "smoke_test": "PASS",
        "batch_shape": list(images.shape),
        "mask_shape": list(masks.shape),
        "pred_masks_shape": list(outputs["pred_masks"].shape),
        "pred_iou_shape": list(outputs["pred_iou"].shape),
        "loss": float(loss.item()),
        "loss_parts": {k: float(v.detach().float().mean().item()) for k, v in parts.items()},
        "encoder_gradient_abs_sum": encoder_grad,
        "decoder_gradient_abs_sum": head_grad,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_seconds": time.time() - start,
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
    }, ensure_ascii=False, indent=2))


def run_zero_shot(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.pretrained, device)
    val_loader = make_loader(args.root, "VAL", args.image_size, args.val_batch_size, args.workers, args.seed, False)
    evaluate_full(model, val_loader, device, args.root, "VAL", Path(args.output_dir) / "zero_shot", args.viz_limit)


def run_training(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    train_loader = make_loader(args.root, "TR", args.image_size, args.batch_size, args.workers, args.seed, True)
    val_loader = make_loader(args.root, "VAL", args.image_size, args.val_batch_size, args.workers, args.seed, False)
    model = build_model(args.pretrained, device)
    handler = make_loss_handler()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr_encoder},
            {"params": model.seg_head.parameters(), "lr": args.lr_head},
        ], weight_decay=0.05, betas=(0.9, 0.999), eps=1e-8,
    )
    optimizer_param_count = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    model_param_count = sum(p.numel() for p in model.parameters())
    if optimizer_param_count != model_param_count:
        raise RuntimeError(f"Optimizer covers {optimizer_param_count} params, model has {model_param_count}")

    warmup_epochs = min(5, max(1, args.epochs // 10))
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - warmup_epochs), eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )

    best_sm = -float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history_path = output_dir / "training_history.jsonl"
    print(json.dumps({
        "device": str(device), "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset),
        "model_parameters": model_param_count, "all_parameters_trainable": all(p.requires_grad for p in model.parameters()),
        "optimizer_parameter_count": optimizer_param_count, "batch_size": args.batch_size,
        "gradient_accumulation": args.accumulate, "effective_batch_size": args.batch_size * args.accumulate,
        "image_size": args.image_size, "epochs": args.epochs,
        "lr_encoder": args.lr_encoder, "lr_decoder_heads": args.lr_head,
        "precision": "FP32", "TF32": False,
    }, ensure_ascii=False, indent=2))

    for epoch in range(args.epochs):
        model.train()
        epoch_start = time.time()
        loss_values: List[float] = []
        component_values: Dict[str, List[float]] = {}
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batch_index, batch in progress:
            images = batch["images"].to(device, non_blocking=True)
            masks = batch["masks"].to(device, non_blocking=True)
            outputs = model(images)
            loss, parts = compute_s3od_loss(outputs, masks, epoch, handler)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch + 1}, batch={batch_index}: {loss.item()}")

            group_start = (batch_index // args.accumulate) * args.accumulate
            group_size = min(args.accumulate, len(train_loader) - group_start)
            (loss / group_size).backward()
            if (batch_index + 1) % args.accumulate == 0 or batch_index + 1 == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_values.append(float(loss.detach().item()))
            for name, value in parts.items():
                component_values.setdefault(name, []).append(float(value.detach().float().mean().item()))
            if batch_index % 25 == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        scheduler.step()
        val_metrics = validate_fast(model, val_loader, device)
        train_summary = {"train_loss": float(np.mean(loss_values))}
        train_summary.update({f"train_{k}": float(np.mean(v)) for k, v in component_values.items()})
        epoch_record = {
            "epoch": epoch + 1,
            "seconds": time.time() - epoch_start,
            "lr_encoder_next": optimizer.param_groups[0]["lr"],
            "lr_head_next": optimizer.param_groups[1]["lr"],
            **train_summary,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
        }
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(epoch_record, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(epoch_record, ensure_ascii=False, indent=2, allow_nan=False))

        current_sm = float(val_metrics["Sm"])
        if current_sm > best_sm + args.min_delta:
            best_sm = current_sm
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            atomic_save_checkpoint(output_dir / "best.pth", model, epoch + 1, val_metrics)
            print(f"Saved best.pth at epoch {best_epoch}: val Sm={best_sm:.6f}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}; best epoch={best_epoch}, best val Sm={best_sm:.6f}")
            break

    summary = {"best_epoch": best_epoch, "best_val_Sm": best_sm, "epochs_completed": epoch + 1}
    with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_final_eval(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_path = Path(args.output_dir) / "best.pth"
    if not best_path.is_file():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {best_path}")
    model = build_model(str(best_path), device)
    for split in ("VAL", "TE"):
        loader = make_loader(args.root, split, args.image_size, args.val_batch_size, args.workers, args.seed, False)
        evaluate_full(model, loader, device, args.root, split, Path(args.output_dir) / "final", args.viz_limit)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="S3OD-Synth RGB fine-tuning on USOD10K")
    parser.add_argument("mode", choices=["smoke", "zero-shot", "train", "final-eval"])
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-encoder", type=float, default=1e-5)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--viz-limit", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.val_batch_size < 1 or args.accumulate < 1:
        raise ValueError("Batch sizes and accumulation must be positive")
    if args.mode == "smoke":
        run_smoke(args)
    elif args.mode == "zero-shot":
        run_zero_shot(args)
    elif args.mode == "train":
        run_training(args)
    elif args.mode == "final-eval":
        run_final_eval(args)


if __name__ == "__main__":
    main()
