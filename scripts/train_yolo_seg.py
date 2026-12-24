#!/usr/bin/env python3
"""Fine-tune a small pretrained Ultralytics instance-segmentation model on PackWISE.

Select hyperparameters with validation, not test. Ultralytics may download
pretrained weights on first use. Check AGPL licensing before commercial use.
"""
import argparse
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/packwise_yolo/dataset.yaml'))
    p.add_argument('--weights',default='yolo11n-seg.pt',help='Pretrained weights (can use yolo26n-seg.pt on newer releases)')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--device',default='0')
    p.add_argument('--project',default='results/yolo_training')
    p.add_argument('--name',default='packwise_nano')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if not args.data.is_file():p.error('Dataset YAML not found. Run export_packwise_yolo.py first.')
    from ultralytics import YOLO
    model=YOLO(args.weights)
    model.train(data=str(args.data.resolve()),epochs=args.epochs,imgsz=args.imgsz,
        batch=args.batch,patience=args.patience,device=args.device,
        project=args.project,name=args.name,workers=args.workers,seed=args.seed,
        deterministic=True,amp=True,plots=True,save=True,exist_ok=False)
    print('Training done. Use best.pt inside printed run directory.')

if __name__=='__main__':main()
