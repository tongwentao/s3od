from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'s3od'));sys.path.insert(0,str(ROOT/'synth_sod'))
from usod10k.role_conditioned_experiment import RoleDataset,RoleConditionedS3OD
@torch.no_grad()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--role-vectors',type=Path,required=True);ap.add_argument('--adapter',type=Path,required=True);ap.add_argument('--size',type=int,default=512);ap.add_argument('--role',type=int,default=2);ap.add_argument('--role-specific-heads',action='store_true');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');vec=torch.load(a.role_vectors,map_location='cpu',weights_only=True).float().to(dev);m=RoleConditionedS3OD(a.checkpoint,vec.shape[1],dev);st=torch.load(a.adapter,map_location='cpu',weights_only=True)['state_dict'];
 if a.role_specific_heads:m.enable_role_specific_heads()
 m.load_state_dict(st,strict=True);m.to(dev).eval();out=[]
 for split in ['train','val']:
  ds=RoleDataset(a.data,split,a.size,False)
  for b in DataLoader(ds,batch_size=1,shuffle=False,num_workers=0):
   im=b['image'].to(dev);gt=b['masks'][:,a.role].to(dev);path,ph,pw=m.frozen_path1(im);log,_=m.forward_from_path(path,vec[None],ph,pw);log=F.interpolate(log[:,a.role:a.role+1],size=(a.size,a.size),mode='bilinear',align_corners=False)[:,0];p=log.sigmoid(); fg=gt.mean().item(); pred=p.mean().item(); mae=(p-gt).abs().mean().item(); fg_mae=(p[gt>.5]-gt[gt>.5]).abs().mean().item() if (gt>.5).any() else 0; bg_mae=(p[gt<=.5]-gt[gt<=.5]).abs().mean().item() if (gt<=.5).any() else 0; out.append({'split':split,'key':b['key'][0],'gt_fg':fg,'pred_mean':pred,'mae':mae,'fg_mae':fg_mae,'bg_mae':bg_mae,'gt_pixels':int((gt>.5).sum()),'pred_pixels':int((p>.5).sum())})
 a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
