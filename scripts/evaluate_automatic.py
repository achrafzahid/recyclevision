#!/usr/bin/env python3
"""Evaluate automatic YOLO masks and YOLO-box->SAM masks on COCO images.

Class-agnostic one-to-one Hungarian matching at IoU >= 0.5. All methods
receive EXACTLY THE SAME YOLO detection proposals; SAM is the mask refiner.
This is NOT directly comparable to oracle-box SAM mean IoU.
"""
from __future__ import annotations
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from rv_transfer_common import image_path,read_image,decode_mask,iou_dice,dump_csv,dump_json


def masks_from_yolo(result, height:int, width:int):
    if result.masks is None or result.boxes is None or len(result.boxes)==0:
        return [],[],[]
    arr=result.masks.data.detach().cpu().numpy()
    boxes=result.boxes.xyxy.detach().cpu().numpy()
    scores=result.boxes.conf.detach().cpu().numpy()
    final=[]
    for m in arr:
        if m.shape != (height,width):
            m=cv2.resize(m,(width,height),interpolation=cv2.INTER_NEAREST)
        final.append(m>0.5)
    return final,boxes,scores


def match_instances(predicted:list[np.ndarray],gt:list[np.ndarray],threshold:float=.5):
    """Return detection-style mask TP/FP/FN and matched mask quality."""
    n,m=len(gt),len(predicted)
    if n==0 and m==0:return {'tp':0,'fp':0,'fn':0,'mean_tp_iou':None,'gt_best_iou':None}
    if n==0:return {'tp':0,'fp':m,'fn':0,'mean_tp_iou':None,'gt_best_iou':None}
    if m==0:return {'tp':0,'fp':0,'fn':n,'mean_tp_iou':None,'gt_best_iou':0.}
    matrix=np.zeros((n,m),dtype=np.float32)
    for i,g in enumerate(gt):
        for j,p in enumerate(predicted):
            matrix[i,j]=iou_dice(p,g)[0]
    rows,cols=linear_sum_assignment(-matrix)
    accepted=[float(matrix[r,c]) for r,c in zip(rows,cols) if matrix[r,c]>=threshold]
    tp=len(accepted)
    return {'tp':tp,'fp':m-tp,'fn':n-tp,
        'mean_tp_iou':float(np.mean(accepted)) if accepted else None,
        'gt_best_iou':float(matrix.max(axis=1).mean())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('data/packwise'))
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--yolo-weights',type=Path,required=True)
    p.add_argument('--sam-checkpoint',type=Path,default=None)
    p.add_argument('--sam-decoder',type=Path,default=None)
    p.add_argument('--device',default='0',help='Ultralytics YOLO device, e.g. 0 or cpu')
    p.add_argument('--sam-device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--max-side',type=int,default=1024)
    p.add_argument('--max-images',type=int,default=0)
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--iou-threshold',type=float,default=.5)
    p.add_argument('--output',type=Path,default=Path('results/automatic_comparison'))
    args=p.parse_args()
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    coco=COCO(str(args.data_root/f'{args.split}.json'))
    model=YOLO(str(args.yolo_weights))
    sampler=None
    if args.sam_checkpoint is not None:
        from train_sam_decoder import sam_with_decoder
        if args.sam_device=='cuda' and not torch.cuda.is_available():p.error('CUDA not available for SAM')
        sam,sampler=sam_with_decoder(args.sam_checkpoint,args.sam_decoder,args.sam_device)
        sam.eval()
    image_ids=sorted(coco.getImgIds())
    if args.max_images:image_ids=image_ids[:args.max_images]
    rows=[]
    for ix,image_id in enumerate(image_ids,1):
        info=coco.imgs[image_id]
        image,_,_=read_image(image_path(args.data_root,args.split,info),args.max_side)
        height,width=image.shape[:2]
        gt=[decode_mask(coco,a,image) for a in coco.imgToAnns[image_id]
            if a.get('segmentation') is not None and not a.get('iscrowd',0)]
        start=time.perf_counter()
        result=model.predict(source=cv2.cvtColor(image, cv2.COLOR_RGB2BGR),device=args.device,imgsz=args.imgsz,conf=args.conf,
                             retina_masks=True,verbose=False)[0]
        yolo_ms=1000*(time.perf_counter()-start)
        masks,boxes,_=masks_from_yolo(result,height,width)
        quality=match_instances(masks,gt,args.iou_threshold)
        rows.append({'split':args.split,'image_id':image_id,'method':'YOLO_trained',
            'gt_objects':len(gt),'pred_objects':len(masks),**quality,
            'inference_ms':round(yolo_ms,3)})
        if sampler is not None:
            start=time.perf_counter()
            with torch.inference_mode():sampler.set_image(image)
            refined=[]
            for box in boxes:
                with torch.inference_mode(): pred,_,_=sampler.predict(box=box,multimask_output=False)
                refined.append(pred[0].astype(bool))
            if args.sam_device=='cuda':torch.cuda.synchronize()
            sam_ms=1000*(time.perf_counter()-start)
            quality=match_instances(refined,gt,args.iou_threshold)
            rows.append({'split':args.split,'image_id':image_id,
                'method':'YOLO_boxes_SAM_finetuned' if args.sam_decoder else 'YOLO_boxes_SAM_original',
                'gt_objects':len(gt),'pred_objects':len(refined),**quality,
                'inference_ms':round(yolo_ms+sam_ms,3)})
        if ix%10==0:print(f'{ix}/{len(image_ids)} images',flush=True)
    if not rows:raise RuntimeError('No images processed')
    dump_csv(args.output/'per_image.csv',rows)
    summary={}
    for method in sorted(set(r['method'] for r in rows)):
        group=[r for r in rows if r['method']==method]
        tp=sum(r['tp'] for r in group);fp=sum(r['fp'] for r in group);fn=sum(r['fn'] for r in group)
        precision=tp/(tp+fp) if tp+fp else 0.
        recall=tp/(tp+fn) if tp+fn else 0.
        summary[method]={'images':len(group),'tp':tp,'fp':fp,'fn':fn,
            'precision_at_mask_iou_threshold':precision,
            'recall_at_mask_iou_threshold':recall,
            'f1_at_mask_iou_threshold':2*precision*recall/(precision+recall) if precision+recall else 0.,
            'mean_gt_best_iou_including_misses':float(np.mean([r['gt_best_iou'] for r in group if r['gt_best_iou'] is not None])),
            'median_inference_ms_per_image':float(np.median([r['inference_ms'] for r in group]))}
    dump_json(args.output/'summary.json',{'config':vars(args),'summary':summary,
        'note':'Class-agnostic auto-instance comparison. YOLO supplies identical boxes to both native YOLO segmentation and SAM hybrid. IoU-matched F1 is not AP/mAP. Time includes image encoding for SAM hybrid. Not directly comparable to oracle-box metrics.'})
    print(summary)

if __name__=='__main__':main()
