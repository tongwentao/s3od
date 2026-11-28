"""Fit an affine sigmoid calibration for one role using train pixels only."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'s3od')); sys.path.insert(0,str(ROOT/'synth_sod'))
from usod10k.role_conditioned_experiment import RoleDataset, RoleConditionedS3OD

@torch.no_grad()
def collect(model, loader, vec, device, size):
    ls=[]; ys=[]; model.eval()
    for b in loader:
        im=b['image'].to(device); gt=b['masks'].to(device); path,ph,pw=model.frozen_path1(im); out,_=model.forward_from_path(path,vec[None],ph,pw); out=F.interpolate(out.flatten(0,1).unsqueeze(1),size=(size,size),mode='bilinear',align_corners=False).view(im.shape[0],4,size,size); ls.append(out.cpu()); ys.append(gt.cpu())
    return torch.cat(ls),torch.cat(ys)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--role-vectors',type=Path,required=True); ap.add_argument('--adapter',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--role',type=int,default=2); ap.add_argument('--size',type=int,default=512); ap.add_argument('--steps',type=int,default=500); ap.add_argument('--role-specific-heads',action='store_true'); a=ap.parse_args()
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); vec=torch.load(a.role_vectors,map_location='cpu',weights_only=True).float().to(dev); model=RoleConditionedS3OD(a.checkpoint,vec.shape[1],dev); state=torch.load(a.adapter,map_location='cpu',weights_only=True)['state_dict'];
    if a.role_specific_heads: model.enable_role_specific_heads()
    model.load_state_dict(state,strict=True); model.to(dev).eval(); tr=RoleDataset(a.data,'train',a.size,False); va=RoleDataset(a.data,'val',a.size,False); tl=DataLoader(tr,batch_size=1,shuffle=False,num_workers=0); vl=DataLoader(va,batch_size=1,shuffle=False,num_workers=0); tx,ty=collect(model,tl,vec,dev,a.size); vx,vy=collect(model,vl,vec,dev,a.size)
    r=a.role; ab=torch.nn.Parameter(torch.tensor([1.,0.])); opt=torch.optim.Adam([ab],lr=.03)
    for _ in range(a.steps):
        scale=F.softplus(ab[0])+1e-3; bias=ab[1]; p=(tx[:,r]*scale+bias).sigmoid(); loss=(p-ty[:,r]).abs().mean()+.2*F.binary_cross_entropy(p.clamp(1e-5,1-1e-5),ty[:,r]); opt.zero_grad(); loss.backward(); opt.step()
    scale=F.softplus(ab[0]).detach()+1e-3; bias=ab[1].detach(); raw=vx.sigmoid(); cal=raw.clone(); cal[:,r]=(vx[:,r]*scale+bias).sigmoid(); raw_mae=(raw-vy).abs().mean().item(); cal_mae=(cal-vy).abs().mean().item(); raw_r=(raw[:,r]-vy[:,r]).abs().mean().item(); cal_r=(cal[:,r]-vy[:,r]).abs().mean().item(); out={'role':r,'train_images':len(tr),'val_images':len(va),'raw_val_MAE':raw_mae,'calibrated_val_MAE':cal_mae,'raw_role_MAE':raw_r,'calibrated_role_MAE':cal_r,'scale':float(scale),'bias':float(bias),'train_loss':float(loss.detach())}; a.output.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
