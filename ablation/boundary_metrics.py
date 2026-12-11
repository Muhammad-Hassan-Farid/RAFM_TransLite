#!/usr/bin/env python3
"""Optional boundary F1 (2px tolerance) and HD95 at resized 256x256 pixel units.

Evaluation only. Defines empty-mask policy explicitly:
* Both empty: BF1=1, HD95=0.
* Only one empty: BF1=0; HD95=NaN and excluded from HD95 summary.
HD95 is therefore a conditional summary over valid, nonempty comparisons.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from rafm.model import build_model
from rafm.data import SegDataset
from rafm.official_data import load_pairs_csv
from rafm.engine import make_loader


def boundary(mask):
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    return m & ~binary_erosion(m, structure=np.ones((3,3), dtype=bool))


def compute(pred, gt, tolerance=2):
    bp, bg = boundary(pred), boundary(gt)
    if not bp.any() and not bg.any():
        return 1.0, 0.0, True
    if not bp.any() or not bg.any():
        return 0.0, float("nan"), False
    dp = distance_transform_edt(~bp)
    dg = distance_transform_edt(~bg)
    precision = float((dg[bp] <= tolerance).mean())
    recall = float((dp[bg] <= tolerance).mean())
    bf1 = 2 * precision * recall / (precision + recall + 1e-12)
    hd95 = float(np.quantile(np.concatenate([dg[bp], dp[bg]]), 0.95))
    return bf1, hd95, True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--pairs-csv",type=Path,required=True)
    p.add_argument("--variant", default="rafm_translite")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--tolerance",type=float,default=2)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
    ckpt=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    model=build_model(a.variant,**ckpt.get("model_kwargs",{})).to(a.device).eval()
    model.load_state_dict(ckpt["model"],strict=True)
    data=load_pairs_csv(a.pairs_csv)
    loader=make_loader(SegDataset(data),a.batch_size,False,num_workers=0)
    rows=[]
    with torch.inference_mode():
        for x,y,ids in loader:
            prediction=(model(x.to(a.device)).sigmoid()>a.threshold).cpu().numpy()[:,0]
            target=y.numpy()[:,0]>.5
            for case,pred,gt in zip(ids,prediction,target):
                bf,hd,valid=compute(pred,gt,a.tolerance)
                rows.append(dict(id=str(case),bf1_2px=bf,hd95_px=hd,hd95_valid=valid))
    with (a.out_dir/"per_image_boundary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    valid=[r["hd95_px"] for r in rows if r["hd95_valid"]]
    summary=dict(n_cases=len(rows),bf1_mean=float(np.mean([r["bf1_2px"] for r in rows])),
                 hd95_mean_px=float(np.mean(valid)) if valid else None,
                 hd95_valid_cases=len(valid),hd95_unscorable_cases=len(rows)-len(valid),
                 pixel_space="256x256 resized masks (NOT physical millimeters)",threshold=a.threshold,
                 tolerance_px=a.tolerance,checkpoint=str(a.checkpoint))
    (a.out_dir/"boundary_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
