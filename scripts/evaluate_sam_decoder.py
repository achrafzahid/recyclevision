#!/usr/bin/env python3
"""Evaluate frozen original SAM or tuned decoder on *the same COCO target IDs*.

Pass --reference-csv results/packwise_validation_full/results.csv for paired
comparison with the previous zero-shot SAM / GrabCut benchmark. Uses 1024px
images and the same minimum area, seed and reference boxes.
"""
from __future__ import annotations
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO

from rv_transfer_common import (image_path,read_image,selected_ids,selected_objects,
    decode_mask,iou_dice,load_reference_ids,dump_csv,dump_json)
from train_sam_decoder import sam_with_decoder


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('data/packwise'))
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/sam_vit_b_01ec64.pth'))
    p.add_argument('--decoder',type=Path,default=None)
    p.add_argument('--reference-csv',type=Path,default=None)
    p.add_argument('--output',type=Path,default=Path('results/sam_finetune/evaluation_val'))
    p.add_argument('--max-side',type=int,default=1024)
    p.add_argument('--max-images',type=int,default=0)
    p.add_argument('--max-objects',type=int,default=3)
    p.add_argument('--min-area',type=float,default=64.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    if args.reference_csv is not None and args.max_images:
        p.error('Use --max-images 0 with --reference-csv to avoid excluding reference IDs')
    coco=COCO(str(args.data_root/f'{args.split}.json'))
    refs=load_reference_ids(args.reference_csv)
    ids,grouped=selected_ids(coco,seed=args.seed,max_images=args.max_images,reference_ids=refs)
    sam,predictor=sam_with_decoder(args.checkpoint,args.decoder,args.device)
    sam.eval()
    rows=[]; encodings=[]; skipped=[]
    for ix,image_id in enumerate(ids,1):
        try:
            image,sx,sy=read_image(image_path(args.data_root,args.split,coco.imgs[image_id]),args.max_side)
        except Exception as exc:
            skipped.append((image_id,str(exc)));continue
        anns=selected_objects(coco,grouped[image_id],image,sx,sy,
            args.min_area,args.max_objects,args.seed,image_id,reference_ids=refs)
        if not anns:continue
        if args.device=='cuda': torch.cuda.synchronize()
        t0=time.perf_counter()
        with torch.inference_mode():predictor.set_image(image)
        if args.device=='cuda': torch.cuda.synchronize()
        encode_ms=1000*(time.perf_counter()-t0)
        encodings.append(encode_ms)
        for ann,box in anns:
            gt=decode_mask(coco,ann,image)
            if not gt.any():continue
            if args.device=='cuda':torch.cuda.synchronize()
            t0=time.perf_counter()
            with torch.inference_mode():masks,_,_=predictor.predict(box=box,multimask_output=False)
            if args.device=='cuda':torch.cuda.synchronize()
            mask_ms=1000*(time.perf_counter()-t0)
            iou,dice=iou_dice(masks[0],gt)
            rows.append({'split':args.split,'image_id':image_id,'annotation_id':ann['id'],
                'category':coco.cats.get(ann['category_id'],{}).get('name','unknown'),
                'method':'SAM_finetuned' if args.decoder else 'SAM_zero_shot',
                'iou':round(iou,6),'dice':round(dice,6),'segmentation_ms':round(mask_ms,3),
                'sam_image_encode_ms':round(encode_ms,3),'box_prompt':'reference_annotation_oracle'})
        if ix%20==0:print(f'{ix}/{len(ids)} images',flush=True)
    if not rows:raise RuntimeError('No results produced')
    dump_csv(args.output/'results.csv',rows)
    summary={'split':args.split,'objects':len(rows),'images':len(set(r['image_id'] for r in rows)),
        'method':rows[0]['method'],'mean_iou':float(np.mean([r['iou'] for r in rows])),
        'mean_dice':float(np.mean([r['dice'] for r in rows])),
        'median_image_encode_ms':float(np.median(encodings)),
        'median_mask_decode_ms':float(np.median([r['segmentation_ms'] for r in rows])),
        'skipped_images':skipped,'reference_csv':str(args.reference_csv) if args.reference_csv else None,
        'note':'Reference box prompts; not automatic detection. Train set not evaluated here.'}
    dump_json(args.output/'summary.json',summary)
    if refs is not None:
        have={(int(r['image_id']),int(r['annotation_id'])) for r in rows}
        missing=refs-have
        dump_json(args.output/'coverage.json',{'reference_pairs':len(refs),'evaluated_pairs':len(have),
            'missing_pairs':sorted([list(x) for x in missing]),
            'note':'Never compute paired gains unless reference pairs match.'})
        print(f'Coverage: {len(have)}/{len(refs)} reference objects')
    print(summary)

if __name__=='__main__':main()
