"""Fit role-wise probability calibration on train logits, then evaluate on VAL."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "s3od")); sys.path.insert(0, str(ROOT / "synth_sod"))
from usod10k.role_conditioned_experiment import RoleDataset, RoleConditionedS3OD, ROLES


@torch.no_grad()
def collect(model, loader, vectors, device, image_size):
    logits, targets = [], []
    model.eval()
    for batch in loader:
        images = batch["image"].to(device); gt = batch["masks"].to(device)
        path, ph, pw = model.frozen_path1(images)
        out, _ = model.forward_from_path(path, vectors[None], ph, pw)
        out = F.interpolate(out.flatten(0, 1).unsqueeze(1), size=(image_size, image_size), mode="bilinear", align_corners=False)
        logits.append(out.view(images.shape[0], 4, image_size, image_size).float().cpu())
        targets.append(gt.float().cpu())
    return torch.cat(logits), torch.cat(targets)


def metrics(logits, gt):
    p = logits.sigmoid(); return float((p - gt).abs().mean()), float(((p >= .5) == (gt >= .5)).float().mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--checkpoint", type=Path, required=True); ap.add_argument("--role-vectors", type=Path, required=True); ap.add_argument("--adapter", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--image-size", type=int, default=512); ap.add_argument("--steps", type=int, default=1200)
    a = ap.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vectors = torch.load(a.role_vectors, map_location="cpu", weights_only=True).float().to(device)
    model = RoleConditionedS3OD(a.checkpoint, vectors.shape[1], device); model.load_state_dict(torch.load(a.adapter, map_location="cpu", weights_only=True)["state_dict"], strict=True); model.to(device).eval()
    train = RoleDataset(a.data, "train", a.image_size, False); val = RoleDataset(a.data, "val", a.image_size, False)
    tr_logits, tr_gt = collect(model, DataLoader(train, batch_size=1, shuffle=False, num_workers=0), vectors, device, a.image_size)
    va_logits, va_gt = collect(model, DataLoader(val, batch_size=1, shuffle=False, num_workers=0), vectors, device, a.image_size)
    raw_mae = metrics(va_logits, va_gt)[0]
    # Role-wise affine calibration in logit space. Fit only on train pixels.
    ab = torch.nn.Parameter(torch.tensor([[1.0, 0.0]] * 4))
    opt = torch.optim.Adam([ab], lr=0.03)
    best = None
    for step in range(a.steps):
        scale = F.softplus(ab[:, :1]) + 1e-3
        bias = ab[:, 1:2]
        pred = (tr_logits * scale[None, :, :, None, None].squeeze(2) + bias[None, :, :, None, None].squeeze(2)).sigmoid()
        # Blend pixel MAE with BCE to avoid a degenerate constant probability.
        loss = (pred - tr_gt).abs().mean() + 0.2 * F.binary_cross_entropy(pred.clamp(1e-5, 1-1e-5), tr_gt)
        opt.zero_grad(); loss.backward(); opt.step()
        if best is None or float(loss) < best[0]: best = (float(loss), ab.detach().clone())
    ab = best[1]; scale = F.softplus(ab[:, :1]) + 1e-3; bias = ab[:, 1:2]
    calibrated = va_logits * scale[None, :, :, None, None].squeeze(2) + bias[None, :, :, None, None].squeeze(2)
    cal_mae = metrics(calibrated, va_gt)[0]
    result = {"train_images": len(train), "val_images": len(val), "raw_val_MAE": raw_mae, "calibrated_val_MAE": cal_mae, "role_scale": scale[:, 0].tolist(), "role_bias": bias[:, 0].tolist(), "train_calibration_loss": best[0], "steps": a.steps}
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
