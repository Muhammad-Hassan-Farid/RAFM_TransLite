#!/usr/bin/env python3
"""Generate reproducible prediction overlays and RAFM response visualizations.

No archived heatmaps or inferred model-to-column mapping is used. A hook captures
actual skip-refinement outputs from a named, trained checkpoint. The displayed
absolute mean-channel feature responses are not probability maps or attention scores.
"""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from rafm.model import build_model
from rafm.data import SegDataset
from rafm.official_data import load_pairs_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--pairs-csv",type=Path,required=True)
    p.add_argument("--variant",default="rafm_translite")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--num-cases",type=int,default=8)
    p.add_argument("--selection-seed",type=int,default=2026)
    p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
    ckpt=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    model=build_model(a.variant,**ckpt.get("model_kwargs",{})).to(a.device).eval()
    model.load_state_dict(ckpt["model"],strict=True)
    records=load_pairs_csv(a.pairs_csv)
    rng=random.Random(a.selection_seed)
    chosen=sorted(rng.sample(range(len(records)),min(a.num_cases,len(records))))
    ds=SegDataset(records)
    meta=[]
    levels=[]
    handles=[]
    for i,stage in enumerate(model.dec):
        def save_level(_, inputs, out, idx=i):
            levels.append((idx,out.detach().cpu()))
        handles.append(stage.refine.register_forward_hook(save_level))
    try:
        for j in chosen:
            x,y,id=ds[j]
            levels.clear()
            with torch.no_grad():
                logits=model(x[None].to(a.device))
            pred=(logits.sigmoid().cpu()[0,0].numpy()>a.threshold)
            gt=y[0].numpy()>.5
            rgb=x.permute(1,2,0).numpy()
            ov=rgb.copy()
            # Red false positives, cyan false negatives; correct lesions semi-green.
            fp=pred & ~gt; fn=~pred & gt; tp=pred & gt
            ov[tp] = .55*ov[tp] + .45*np.array([0,1,0])
            ov[fp] = .40*ov[fp] + .60*np.array([1,0,0])
            ov[fn] = .40*ov[fn] + .60*np.array([0,1,1])
            fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
            axes[0,0].imshow(rgb);axes[0,0].set_title("Dermoscopic input")
            axes[0,1].imshow(gt,cmap="gray",vmin=0,vmax=1);axes[0,1].set_title("Reference lesion mask")
            axes[0,2].imshow(pred,cmap="gray",vmin=0,vmax=1);axes[0,2].set_title("Predicted lesion mask")
            axes[0,3].imshow(ov);axes[0,3].set_title("TP green | FP red | FN cyan")
            metrics={"id":str(id)}
            for idx,feature in sorted(levels,key=lambda xx:xx[0]):
                # Response magnitude, spatially upsampled; normalized within scale only.
                act=feature.abs().mean(dim=1,keepdim=True)
                m=F.interpolate(act,size=gt.shape,mode="bilinear",align_corners=False)[0,0].numpy()
                lo,hi=np.percentile(m,[5,95]);normalized=np.clip((m-lo)/(hi-lo+1e-8),0,1)
                ax=axes[1,idx];ax.imshow(rgb,alpha=.35)
                ax.imshow(normalized,cmap="inferno",alpha=.68,vmin=0,vmax=1)
                ax.set_title(f"{model.config['skip'].upper()} skip {idx+1}")
                inside=float(normalized[gt].mean()) if gt.any() else None
                outside=float(normalized[~gt].mean()) if (~gt).any() else None
                metrics[f"skip{idx+1}_inside"] = inside
                metrics[f"skip{idx+1}_outside"] = outside
                metrics[f"skip{idx+1}_inside_minus_outside"] = inside-outside if inside is not None and outside is not None else None
            for ax in axes.flat:ax.axis("off")
            fig.suptitle(f"Case: {id} | Variant: {a.variant} | seed: {ckpt.get('seed','NA')}",fontsize=12)
            fig.savefig(a.out_dir / f"case_{len(meta)+1:03d}.png",dpi=180,bbox_inches="tight")
            plt.close(fig)
            meta.append(metrics)
    finally:
        for h in handles:h.remove()
    with (a.out_dir/"response_roi_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(meta[0]));writer.writeheader();writer.writerows(meta)
    (a.out_dir/"selection.json").write_text(json.dumps(dict(variant=a.variant, checkpoint=str(a.checkpoint),
        selection="fixed random sample of test images (not selected for high performance)",
        selection_seed=a.selection_seed,threshold=a.threshold, cases=[x["id"] for x in meta],
        note="Feature-response magnitude is not a calibrated attention probability or proof of background suppression."),indent=2)+"\n")
    print(f"Generated {len(meta)} traceable figures in {a.out_dir}")

if __name__=='__main__':main()
