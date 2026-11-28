"""Small role-conditioned S3OD adapter experiment on WebUI-approved masks.

The DINOv3 encoder and original DPT decoder stay frozen.  A trainable FiLM
adapter maps fixed SigLIP text embeddings for R0..R3 to feature modulation,
followed by a single role-conditioned mask head.  The exported dataset is
image-disjoint between train and validation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "s3od"))
sys.path.insert(0, str(REPO / "synth_sod"))
from s3od.model import DPTSegmentation, MultiMaskHead  # noqa: E402

ROLES = ("R0", "R1", "R2", "R3")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class RoleDataset(Dataset):
    def __init__(self, root: Path, split: str, image_size: int, augment: bool = False):
        self.root, self.image_size, self.augment = root, image_size, augment
        rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines() if line.strip()]
        self.rows = [row for row in rows if row["split"] == split]
        self.roles = {role: i for i, role in enumerate(ROLES)}

    def __len__(self): return len(self.rows)

    def _one(self, path: Path, mode: str):
        with Image.open(path) as im: return im.convert(mode)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self._one(self.root / row["image"], "RGB")
        masks = [self._one(self.root / row["masks"][role], "L") for role in ROLES]
        ow, oh = image.size
        scale = self.image_size / max(ow, oh)
        rw, rh = max(1, round(ow * scale)), max(1, round(oh * scale))
        image = image.resize((rw, rh), Image.Resampling.BILINEAR)
        masks = [mask.resize((rw, rh), Image.Resampling.NEAREST) for mask in masks]
        left, top = (self.image_size-rw)//2, (self.image_size-rh)//2
        canvas = Image.new("RGB", (self.image_size, self.image_size), (0, 0, 0)); canvas.paste(image, (left, top))
        mask_canvas = []
        for mask in masks:
            c = Image.new("L", (self.image_size, self.image_size), 0); c.paste(mask, (left, top)); mask_canvas.append(c)
        if self.augment:
            if random.random() < .5:
                canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask_canvas = [m.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for m in mask_canvas]
            if random.random() < .3: canvas = ImageEnhance.Brightness(canvas).enhance(random.uniform(.92, 1.08))
            if random.random() < .3: canvas = ImageEnhance.Contrast(canvas).enhance(random.uniform(.92, 1.08))
        image_t = (torch.from_numpy(np.asarray(canvas, np.float32).transpose(2,0,1))/255. - MEAN) / STD
        masks_t = torch.stack([torch.from_numpy(np.asarray(m, np.float32)/255.) for m in mask_canvas])
        return {"image": image_t.float(), "masks": masks_t.float(), "key": row["key"], "size": (ow, oh), "sample_weight": float(row.get("sample_weight", 1.0))}


class RoleMaskHead(nn.Module):
    def __init__(self, base: MultiMaskHead):
        super().__init__()
        self.output_conv1 = nn.Conv2d(256, 128, 3, padding=1)
        self.upsample_2x = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True))
        self.mask_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
        self._initialize_from(base)

    def _initialize_from(self, base):
        self.output_conv1.load_state_dict(base.output_conv1.state_dict())
        self.upsample_2x.load_state_dict(base.upsample_2x.state_dict())
        for name in ("0.weight", "0.bias", "2.weight", "2.bias"):
            tensors = [head.state_dict()[name] for head in base.mask_heads]
            self.mask_head.state_dict()[name].copy_(torch.stack(tensors).mean(0))

    def forward(self, x, target_size):
        feat = self.output_conv1(x); feat = self.upsample_2x(feat)
        feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False, antialias=True)
        return self.mask_head(feat)


class RoleConditionedS3OD(nn.Module):
    def __init__(self, checkpoint: Path, role_dim: int, device: torch.device):
        super().__init__()
        self.base = DPTSegmentation(num_classes=1, num_outputs=3, encoder_name="dinov3_base", features=256, use_bn=True, use_clstoken=False)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
        self.base.load_state_dict(ck, strict=True)
        self.base.to(device).eval()
        for p in self.base.parameters(): p.requires_grad_(False)
        self.role_adapter = nn.Sequential(nn.Linear(role_dim, 128), nn.GELU(), nn.Linear(128, 512))
        self.mask_head = RoleMaskHead(self.base.seg_head.mask_head)
        self.role_heads = None
        self.iou_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 64), nn.ReLU(True), nn.Linear(64, 1))

    def frozen_path1(self, images):
        h, w = images.shape[-2:]
        features = self.base.extract_intermediate_features(images)
        sh = self.base.seg_head; patch_h, patch_w = h // 16, w // 16
        p = sh.process_encoder_features(features, patch_h, patch_w)
        l1 = sh.scratch.layer1_rn(p[0]); l2 = sh.scratch.layer2_rn(p[1]); l3 = sh.scratch.layer3_rn(p[2]); l4 = sh.scratch.layer4_rn(p[3])
        p4 = sh.scratch.refinenet4(l4, size=l3.shape[2:]); p3 = sh.scratch.refinenet3(p4, l3, size=l2.shape[2:])
        p2 = sh.scratch.refinenet2(p3, l2, size=l1.shape[2:]); return sh.scratch.refinenet1(p2, l1), patch_h, patch_w

    def forward_from_path(self, path1, roles, patch_h, patch_w):
        b, r = roles.shape[:2]
        params = self.role_adapter(roles.reshape(b*r, -1)).view(b*r, 512)
        x = path1[:, None].expand(b, r, *path1.shape[1:]).reshape(b*r, *path1.shape[1:])
        gamma, beta = params[:, :256], params[:, 256:]
        x = x * (1.0 + 0.1 * torch.tanh(gamma).view(b*r, 256, 1, 1)) + 0.1 * torch.tanh(beta).view(b*r, 256, 1, 1)
        if self.role_heads is None:
            mask = self.mask_head(x, (patch_h * 16, patch_w * 16))
        else:
            x_roles = x.view(b, r, *x.shape[1:])
            chunks = []
            for role_index, head in enumerate(self.role_heads):
                chunks.append(head(x_roles[:, role_index], (patch_h * 16, patch_w * 16)))
            mask = torch.stack(chunks, dim=1).flatten(0, 1)
        mask = mask.view(b, r, mask.shape[-2], mask.shape[-1])
        iou = self.iou_head(x).view(b, r)
        return mask, iou

    def enable_role_specific_heads(self):
        if self.role_heads is None:
            self.role_heads = nn.ModuleList([copy.deepcopy(self.mask_head) for _ in range(4)])


def batch_metrics(pred, gt):
    prob = pred.sigmoid(); binary = (prob >= .5).float(); gt_bin = (gt >= .5).float()
    inter = (binary * gt_bin).sum((-1,-2)); union = binary.sum((-1,-2)) + gt_bin.sum((-1,-2)) - inter
    dice = (2*inter+1e-6)/(binary.sum((-1,-2))+gt_bin.sum((-1,-2))+1e-6)
    iou = (inter+1e-6)/(union+1e-6); mae = (prob-gt).abs().mean((-1,-2))
    return {"Dice": float(dice.mean()), "IoU": float(iou.mean()), "MAE": float(mae.mean())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--checkpoint", type=Path, required=True); ap.add_argument("--role-vectors", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--image-size", type=int, default=384); ap.add_argument("--batch-size", type=int, default=2); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seed", type=int, default=20261128); ap.add_argument("--patience", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lr-encoder", type=float, default=2e-7); ap.add_argument("--role-head-lr", type=float, default=None); ap.add_argument("--role2-only", action="store_true"); ap.add_argument("--bce-weight", type=float, default=1.0); ap.add_argument("--dice-weight", type=float, default=1.0); ap.add_argument("--l1-weight", type=float, default=0.0); ap.add_argument("--mse-weight", type=float, default=0.0); ap.add_argument("--role-weights", default="1,1,1,1"); ap.add_argument("--select", choices=("iou", "mae"), default="mae"); ap.add_argument("--no-augment", action="store_true"); ap.add_argument("--init-adapter", type=Path, default=None); ap.add_argument("--unfreeze-decoder", action="store_true"); ap.add_argument("--unfreeze-encoder-blocks", type=int, default=0); ap.add_argument("--role-specific-heads", action="store_true")
    a=ap.parse_args(); a.output.mkdir(parents=True, exist_ok=True); (a.output/"config.json").write_text(json.dumps(vars(a),default=str,indent=2)+"\n"); seed_all(a.seed); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vectors=torch.load(a.role_vectors,map_location="cpu",weights_only=True).float(); role_dim=vectors.shape[1]
    role_weights=torch.tensor([float(x) for x in a.role_weights.split(',')],device=device).view(1,4,1,1)
    if role_weights.numel()!=4 or torch.any(role_weights<=0): raise ValueError("--role-weights must be four positive comma-separated numbers")
    train=RoleDataset(a.data,"train",a.image_size,not a.no_augment); val=RoleDataset(a.data,"val",a.image_size,False)
    tl=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=True); vl=DataLoader(val,batch_size=1,shuffle=False,num_workers=a.workers)
    model=RoleConditionedS3OD(a.checkpoint,role_dim,device).to(device)
    if a.init_adapter is not None:
        init_state = torch.load(a.init_adapter, map_location="cpu", weights_only=True)["state_dict"]
        if any(key.startswith("role_heads.") for key in init_state):
            model.enable_role_specific_heads()
        model.load_state_dict(init_state, strict=True)
    if a.role_specific_heads:
        model.enable_role_specific_heads()
    if a.role2_only and model.role_heads is None:
        raise ValueError("--role2-only requires --role-specific-heads")
    if a.role2_only:
        for index, head in enumerate(model.role_heads):
            if index != 2:
                for parameter in head.parameters():
                    parameter.requires_grad_(False)
    if a.unfreeze_decoder:
        for name, parameter in model.base.seg_head.named_parameters():
            if not (name.startswith("mask_head.") or name.startswith("classifier_head.")):
                parameter.requires_grad_(True)
    if a.unfreeze_encoder_blocks < 0 or a.unfreeze_encoder_blocks > len(model.base.encoder.model.layer):
        raise ValueError("--unfreeze-encoder-blocks must be between 0 and the number of DINO blocks")
    if a.unfreeze_encoder_blocks:
        first = len(model.base.encoder.model.layer) - a.unfreeze_encoder_blocks
        for index, block in enumerate(model.base.encoder.model.layer):
            if index >= first:
                for parameter in block.parameters():
                    parameter.requires_grad_(True)
    encoder_parameter_ids = {id(p) for p in model.base.encoder.parameters()}
    role_head_parameter_ids = {id(p) for p in model.role_heads.parameters()} if model.role_heads is not None else set()
    decoder_params = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_parameter_ids and id(p) not in role_head_parameter_ids]
    role_head_params = [p for p in model.parameters() if p.requires_grad and id(p) in role_head_parameter_ids]
    encoder_params = [p for p in model.base.encoder.parameters() if p.requires_grad]
    groups = [{"params": decoder_params, "lr": a.lr}]
    if role_head_params:
        groups.append({"params": role_head_params, "lr": a.role_head_lr if a.role_head_lr is not None else a.lr})
    if encoder_params:
        groups.append({"params": encoder_params, "lr": a.lr_encoder})
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    roles=vectors.to(device)[None].expand(a.batch_size,-1,-1); best=-1.; best_metrics=None; stale=0; history=[]
    for epoch in range(1,a.epochs+1):
        model.train(); model.base.eval(); losses=[]
        for batch in tl:
            images=batch["image"].to(device); gt=batch["masks"].to(device); n=images.shape[0]; rr=vectors.to(device)[None].expand(n,-1,-1); sample_weights=batch["sample_weight"].to(device).view(n,1,1,1)
            if a.unfreeze_decoder or a.unfreeze_encoder_blocks:
                path,ph,pw=model.frozen_path1(images)
            else:
                with torch.no_grad(): path,ph,pw=model.frozen_path1(images)
            logits,_=model.forward_from_path(path,rr,ph,pw); logits=F.interpolate(logits.flatten(0,1).unsqueeze(1),size=(a.image_size,a.image_size),mode="bilinear",align_corners=False).view(n,4,a.image_size,a.image_size)
            bce=F.binary_cross_entropy_with_logits(logits,gt,reduction='none'); prob=logits.sigmoid(); inter=(prob*gt).sum((-1,-2)); dice=1-(2*inter+1e-5)/(prob.sum((-1,-2))+gt.sum((-1,-2))+1e-5); l1=(prob-gt).abs(); mse=(prob-gt).square(); weights=role_weights / role_weights.mean(); pixel_norm=float(logits.shape[-1]*logits.shape[-2]*4); bce=(bce*weights*sample_weights).sum()/sample_weights.sum()/pixel_norm; dice=(dice*weights.view(1,4)*sample_weights.view(n,1)).sum()/sample_weights.sum()/4; l1=(l1*weights*sample_weights).sum()/sample_weights.sum()/pixel_norm; mse=(mse*weights*sample_weights).sum()/sample_weights.sum()/pixel_norm; loss=a.bce_weight*bce+a.dice_weight*dice+a.l1_weight*l1+a.mse_weight*mse
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0); opt.step(); losses.append(float(loss.detach()))
        model.eval(); vals=[]
        with torch.no_grad():
            for batch in vl:
                images=batch["image"].to(device); gt=batch["masks"].to(device); path,ph,pw=model.frozen_path1(images); logits,_=model.forward_from_path(path,vectors.to(device)[None],ph,pw); logits=F.interpolate(logits.flatten(0,1).unsqueeze(1),size=(a.image_size,a.image_size),mode="bilinear",align_corners=False).view(1,4,a.image_size,a.image_size); vals.append(batch_metrics(logits,gt))
        metrics={k:float(np.mean([v[k] for v in vals])) for k in vals[0]}; metrics.update(epoch=epoch,train_loss=float(np.mean(losses))); history.append(metrics); print(json.dumps(metrics),flush=True)
        score=metrics["IoU"] if a.select == "iou" else -metrics["MAE"]
        min_delta = 0.0 if a.select == "mae" else 1e-4
        if score>best+min_delta: best=score; best_metrics=metrics.copy(); stale=0; torch.save({"state_dict":model.state_dict(),"epoch":epoch,"metrics":metrics,"role_vectors":vectors.cpu()},a.output/"best_role_conditioned.pth")
        else: stale+=1
        if stale>=a.patience: break
    (a.output/"history.json").write_text(json.dumps(history,indent=2)+"\n")
    (a.output/"summary.json").write_text(json.dumps({"device":str(device),"train_images":len(train),"val_images":len(val),"best_selection_score":best,"saved_checkpoint_metrics":best_metrics,"min_epoch_val_metrics":min(history,key=lambda row: row["MAE"]) if history else {},"epochs_completed":len(history),"role_vectors":str(a.role_vectors)},indent=2)+"\n")


if __name__ == "__main__": main()
