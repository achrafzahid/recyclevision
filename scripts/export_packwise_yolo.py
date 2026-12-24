#!/usr/bin/env python3
"""Convert PackWISE COCO instance masks into single-class YOLO segmentation labels.

All objects are labeled 'waste' (class 0) so the model learns generic instance
segmentation; dataset categories remain available in original COCO JSON.
Contours approximate masks; holes/disconnected islands are not retained.
Outputs SYMLINKS to original JPEG files, so use on Linux or change as needed.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml
from rv_transfer_common import image_path


def mask_to_polygon(mask: np.ndarray, epsilon_fraction=0.002):
    h,w=mask.shape
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    contour=max(contours,key=cv2.contourArea) # one YOLO line per annotated instance
    if cv2.contourArea(contour)<4:return None
    epsilon=max(0.5,epsilon_fraction*cv2.arcLength(contour,True))
    points=cv2.approxPolyDP(contour,epsilon,True).reshape(-1,2)
    if len(points)<3:return None
    points=points.astype(np.float64)
    points[:,0]=np.clip(points[:,0]/w,0,1)
    points[:,1]=np.clip(points[:,1]/h,0,1)
    return points


def convert_split(coco,root,split,out,max_images=0,epsilon=0.002):
    image_dir=out/'images'/split
    label_dir=out/'labels'/split
    image_dir.mkdir(parents=True,exist_ok=True)
    label_dir.mkdir(parents=True,exist_ok=True)
    stats={'images':0,'annotations':0,'written':0,'skipped_invalid':0,'missing_images':0}
    ids=sorted(coco.getImgIds())
    if max_images:ids=ids[:max_images]
    for iid in ids:
        info=coco.imgs[iid]
        try:src=image_path(root,split,info)
        except FileNotFoundError:
            stats['missing_images']+=1;continue
        # COCO image IDs guarantee stable, collision-resistant names even with duplicate stems.
        fname=f'{int(iid):07d}_{src.stem}{src.suffix.lower()}'
        dest=image_dir/fname
        if not dest.exists():dest.symlink_to(src.resolve())
        lines=[]
        for ann in coco.imgToAnns[iid]:
            if ann.get('iscrowd',0) or not ann.get('segmentation'):continue
            stats['annotations']+=1
            mask=coco.annToMask(ann)
            polygon=mask_to_polygon(mask,epsilon)
            if polygon is None:
                stats['skipped_invalid']+=1;continue
            lines.append('0 '+' '.join(f'{v:.6f}' for v in polygon.ravel()))
            stats['written']+=1
        (label_dir/f'{Path(fname).stem}.txt').write_text('\n'.join(lines)+'\n' if lines else '',encoding='utf-8')
        stats['images']+=1
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=Path('data/packwise'))
    p.add_argument('--output',type=Path,default=Path('data/packwise_yolo'))
    p.add_argument('--max-images',type=int,default=0,help='limit each split for dry runs; 0 = all')
    p.add_argument('--epsilon',type=float,default=.002,help='fraction of contour perimeter used for simplification')
    args=p.parse_args()
    from pycocotools.coco import COCO
    if args.epsilon<0 or args.max_images<0:p.error('Invalid epsilon or max-images')
    out=args.output.resolve()
    stats={}
    for split in ['train','val','test']:
        coco=COCO(str(args.data_root/f'{split}.json'))
        stats[split]=convert_split(coco,args.data_root,split,out,args.max_images,args.epsilon)
        print(split,stats[split])
    yaml_data={'path':str(out),'train':'images/train','val':'images/val','test':'images/test','names':{0:'waste'}}
    (out/'dataset.yaml').write_text(yaml.safe_dump(yaml_data,sort_keys=False))
    (out/'conversion_summary.json').write_text(json.dumps({'config':vars(args)|{'data_root':str(args.data_root),'output':str(out)},'splits':stats,
        'limitations':'Single-class; each COCO instance uses largest external contour. Holes and disconnected parts may be lost; labels are polygon approximations. Symlink targets must exist.'},indent=2,default=str))
    print('Dataset:',out/'dataset.yaml')

if __name__=='__main__':main()
