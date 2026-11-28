"""Compare original S3OD heads with role-conditioned adapter on approved VAL."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'s3od')); sys.path.insert(0,str(ROOT/'synth_sod'))
from s3od.model import DPTSegmentation
from usod10k.role_conditioned_experiment import RoleDataset, RoleConditionedS3OD, ROLES, MEAN, STD
from model_training.metrics import EvaluationMetrics

def scores(pred, gt):
    prob=pred.sigmoid() if pred.min()<0 or pred.max()>1 else pred
    binary=(prob>=.5).float(); gtbin=(gt>=.5).float(); inter=(binary*gtbin).sum((-1,-2)); union=binary.sum((-1,-2))+gtbin.sum((-1,-2))-inter
    dice=(2*inter+1e-6)/(binary.sum((-1,-2))+gtbin.sum((-1,-2))+1e-6); iou=(inter+1e-6)/(union+1e-6); mae=(prob-gt).abs().mean((-1,-2))
    return float(dice.mean()),float(iou.mean()),float(mae.mean())

@torch.no_grad()
def eval_all(args):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ds=RoleDataset(args.data,'val',args.image_size,False); dl=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)
    base=DPTSegmentation(num_classes=1,num_outputs=3,encoder_name='dinov3_base',features=256,use_bn=True,use_clstoken=False)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)['state_dict']; base.load_state_dict(ck,strict=True); base.to(device).eval()
    rolevec=torch.load(args.role_vectors,map_location='cpu',weights_only=True).float().to(device)
    cond=RoleConditionedS3OD(args.checkpoint,rolevec.shape[1],device)
    if args.role_specific_heads:
        cond.enable_role_specific_heads()
    state=torch.load(args.adapter,map_location='cpu',weights_only=True)['state_dict']; cond.load_state_dict(state,strict=True); cond.to(device).eval()
    sums={name:{'Dice':[],'IoU':[],'MAE':[],'Sm':[]} for name in ('original_selected','original_oracle','role_conditioned')}
    role_sums={role:{'Dice':[],'IoU':[],'MAE':[],'Sm':[]} for role in ROLES}
    pairwise_iou=[]; pairwise_diff=[]
    for batch in dl:
        images=batch['image'].to(device); gt=batch['masks'].to(device)
        out=base(images); masks=out['pred_masks'].sigmoid()[0]; selected=int(out['pred_iou'].argmax(1)[0]);
        path,ph,pw=cond.frozen_path1(images); logits,_=cond.forward_from_path(path,rolevec[None],ph,pw); role_masks=logits.sigmoid()[0]
        role_bin=(role_masks >= .5)
        local_iou=[]; local_diff=[]
        for a in range(len(ROLES)):
            for b in range(a+1,len(ROLES)):
                inter=(role_bin[a]&role_bin[b]).sum().item(); union=(role_bin[a]|role_bin[b]).sum().item()
                local_iou.append(inter/max(union,1)); local_diff.append((role_bin[a]!=role_bin[b]).float().mean().item())
        pairwise_iou.extend(local_iou); pairwise_diff.extend(local_diff)
        for rid,role in enumerate(ROLES):
            target=gt[0,rid]
            d,i,m=scores(masks[selected],target); sums['original_selected']['Dice'].append(d); sums['original_selected']['IoU'].append(i); sums['original_selected']['MAE'].append(m)
            best=max((scores(m,target),j) for j,m in enumerate(masks))[0]; sums['original_oracle']['Dice'].append(best[0]); sums['original_oracle']['IoU'].append(best[1]); sums['original_oracle']['MAE'].append(best[2])
            d,i,m=scores(role_masks[rid],target); sums['role_conditioned']['Dice'].append(d); sums['role_conditioned']['IoU'].append(i); sums['role_conditioned']['MAE'].append(m)
            role_sums[role]['Dice'].append(d); role_sums[role]['IoU'].append(i); role_sums[role]['MAE'].append(m)
            for key,pred in [('original_selected',masks[selected]),('original_oracle',masks[max(range(masks.shape[0]),key=lambda j:scores(masks[j],target)[1])]),('role_conditioned',role_masks[rid])]:
                sm=EvaluationMetrics(device=str(device),sm_only=True); sm.step(pred,target.clone()); sums[key]['Sm'].append(sm.metrics['s_score'][-1])
            role_sums[role]['Sm'].append(sums['role_conditioned']['Sm'][-1])
    result={k:{metric:float(np.mean(vals)) for metric,vals in v.items()} for k,v in sums.items()}
    report={'val_images':len(ds),'val_role_instances':len(ds)*4,'results':result,'role_conditioned_by_role':{role:{metric:float(np.mean(vals)) for metric,vals in metrics_by.items()} for role,metrics_by in role_sums.items()},'role_output_diversity':{'mean_pairwise_binary_IoU':float(np.mean(pairwise_iou)),'mean_pairwise_pixel_difference':float(np.mean(pairwise_diff))}}
    print(json.dumps(report,indent=2)); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--role-vectors',type=Path,required=True); ap.add_argument('--adapter',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--image-size',type=int,default=384); ap.add_argument('--role-specific-heads',action='store_true'); eval_all(ap.parse_args())
