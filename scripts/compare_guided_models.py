#!/usr/bin/env python3
"""Pair SAM tuned predictions with original SAM/GrabCut using COCO IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(baseline, finetuned):
    keys=['split','image_id','annotation_id']
    baseline=baseline.copy()
    baseline=baseline[baseline['method'].isin(['SAM','GrabCut'])]
    base=baseline.pivot_table(index=keys,columns='method',values='iou',aggfunc='first').reset_index()
    tuned=finetuned[finetuned['method']=='SAM_finetuned'][keys+['iou']].rename(columns={'iou':'SAM_finetuned'})
    merged=base.merge(tuned,on=keys,how='inner',validate='one_to_one')
    if len(merged)==0:raise ValueError('No paired objects. Check split and image/annotation IDs.')
    delta=merged['SAM_finetuned']-merged['SAM']
    return merged, {'paired_objects':len(merged),'original_mean_iou':float(merged['SAM'].mean()),
        'fine_tuned_mean_iou':float(merged['SAM_finetuned'].mean()),
        'grabcut_mean_iou':float(merged['GrabCut'].mean()),
        'mean_iou_gain_vs_original_sam':float(delta.mean()),
        'finetuned_wins':int((delta>0).sum()),'original_wins':int((delta<0).sum()),
        'ties':int((delta==0).sum()),
        'warning':'Only reference-box-guided segmentation. Evaluate additional unseen domains to check fine-tune generalization.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-csv',required=True,type=Path)
    p.add_argument('--finetuned-csv',required=True,type=Path)
    p.add_argument('--output',default=Path('results/sam_finetune/comparison'),type=Path)
    args=p.parse_args()
    frame,summary=summarize(pd.read_csv(args.baseline_csv),pd.read_csv(args.finetuned_csv))
    args.output.mkdir(parents=True,exist_ok=True)
    frame.to_csv(args.output/'paired_comparison.csv',index=False)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
