"""Fit train-only scalar logit calibration and report validation MAE."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'s3od')); sys.path.insert(0,str(ROOT/'synth_sod'))
from usod10k.role_conditioned_experiment import RoleDataset, RoleConditionedS3OD, ROLES

@torch.no_grad()
def collect(model, ds, vectors, device, image_size):
    dl=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0); logits=[]; gts=[]
    for batch in dl:
        im=batch['image'].to(device); gt=batch['masks'].to(device); path,ph,pw=model.frozen_path1(im); z,_=model.forward_from_path(path,vectors[None],ph,pw); logits.append(z.cpu().float()); gts.append(gt.cpu().float())
    return torch.cat(logits),torch.cat(gts)

def fit(logits,gt,kind):
    # Sample pixels for optimization; evaluation remains exact over all pixels.
    rng=np.random.default_rng(20261128); L=logits.numpy(); Y=gt.numpy(); n,r,h,w=L.shape
    flat=L.reshape(n*r,-1); y=Y.reshape(n*r,-1)
    idx=rng.choice(flat.shape[1],min(500000,flat.shape[1]),replace=False); flat=flat[:,idx]; y=y[:,idx]
    if kind=='global':
        def fun(q):
            p=1/(1+np.exp(-q[0]*flat-q[1])); return np.abs(p-y).mean()
        res=minimize(fun,[1.,0.],method='Nelder-Mead',options={'maxiter':200})
        return {'a':float(res.x[0]),'b':float(res.x[1]),'train_sample_mae':float(res.fun)}
    if kind=='role':
        def fun2(q):
            a=np.repeat(q[:4],n)[:,None]; b=np.repeat(q[4:],n)[:,None]
            p=1/(1+np.exp(-a*flat-b)); return np.abs(p-y).mean()
        res=minimize(fun2,np.r_[np.ones(4),np.zeros(4)],method='Nelder-Mead',options={'maxiter':500})
        return {'a':[float(x) for x in res.x[:4]],'b':[float(x) for x in res.x[4:]],'train_sample_mae':float(res.fun)}
    raise ValueError(kind)

def apply(logits,cal):
    L=logits.numpy()
    if isinstance(cal['a'],list):
        p=1/(1+np.exp(-np.asarray(cal['a'])[None,:,None,None]*L-np.asarray(cal['b'])[None,:,None,None]))
    else: p=1/(1+np.exp(-cal['a']*L-cal['b']))
    return p

def metrics(prob,gt):
    y=gt.numpy(); mae=np.abs(prob-y).mean(); bin=(prob>=.5); g=y>=.5; inter=(bin&g).sum((2,3)); union=(bin|g).sum((2,3)); iou=((inter+1e-6)/(union+1e-6)).mean(); dice=((2*inter+1e-6)/(bin.sum((2,3))+g.sum((2,3))+1e-6)).mean(); return {'MAE':float(mae),'IoU':float(iou),'Dice':float(dice)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--role-vectors',type=Path,required=True); ap.add_argument('--adapter',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--image-size',type=int,default=384); a=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); vectors=torch.load(a.role_vectors,map_location='cpu',weights_only=True).float().to(device); model=RoleConditionedS3OD(a.checkpoint,vectors.shape[1],device); model.load_state_dict(torch.load(a.adapter,map_location='cpu',weights_only=True)['state_dict'],strict=True); model.to(device).eval()
    tr=RoleDataset(a.data,'train',a.image_size,False); va=RoleDataset(a.data,'val',a.image_size,False); tl,tg=collect(model,tr,vectors,device,a.image_size); vl,vg=collect(model,va,vectors,device,a.image_size)
    out={'uncalibrated_train':metrics(tg.new_tensor(1/(1+np.exp(-tl.numpy()))),tg),'uncalibrated_val':metrics(1/(1+np.exp(-vl.numpy())),vg)}
    for kind in ('global','role'):
        cal=fit(tl,tg,kind); out[kind]={'calibration':cal,'train':metrics(apply(tl,cal),tg),'val':metrics(apply(vl,cal),vg)}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
