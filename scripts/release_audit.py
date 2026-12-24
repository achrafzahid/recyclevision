#!/usr/bin/env python3
"""Audit the local RecycleVision repository for portfolio/academic release readiness.

Read-only: prints a checklist and optional JSON. Does not upload data or weights.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

REQUIRED = {
 "PackWISE train/val/test annotations": ["data/packwise/train.json", "data/packwise/val.json", "data/packwise/test.json"],
 "zero-shot SAM checkpoint": ["checkpoints/sam_vit_b_01ec64.pth"],
 "zero-shot code": ["scripts/batch_packwise_val.py", "scripts/robustness_packwise.py"],
 "guided validation and test": ["results/packwise_validation_full/summary.json", "results/packwise_test_final/summary.json"],
 "robustness study": ["results/packwise_robustness_full/robustness_summary.json"],
 "fine-tuning evidence": ["results/sam_finetune/best_decoder.pth", "results/sam_finetune/comparison/summary.json"],
 "trained YOLO": ["runs/segment/results/yolo_training/packwise_nano/weights/best.pt"],
 "automatic validation": ["results/automatic_comparison/summary.json"],
 "interactive app": ["app/main.py"],
 "README and packaging": ["README.md", "pyproject.toml"],
}
OPTIONAL = {
 "automatic test evaluation": ["results/automatic_test_yolo_coco/summary.json", "results/automatic_test_trained_and_hybrid/summary.json"],
 "result analysis dashboard": ["app/recyclevision_results_dashboard.py"],
 "training dashboard": ["app/recyclevision_transfer_dashboard.py"],
}

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def audit(root: Path, hash_models: bool = False) -> dict:
    sections={}
    for label, group in (("required", REQUIRED),("optional",OPTIONAL)):
        sections[label] = []
        for name, paths in group.items():
            absent = [p for p in paths if not (root/p).is_file()]
            sections[label].append({"name":name,"pass":not absent,"missing":absent})
    models=[]
    for path in ("checkpoints/sam_vit_b_01ec64.pth","results/sam_finetune/best_decoder.pth", "runs/segment/results/yolo_training/packwise_nano/weights/best.pt"):
        f=root/path
        if f.is_file():
            models.append({"path":path,"bytes":f.stat().st_size,"sha256":sha256(f) if hash_models else "run with --hash-models"})
    return {"required_pass":all(x['pass'] for x in sections['required']),"checks":sections,"models":models}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--hash-models',action='store_true')
    a=p.parse_args()
    report=audit(a.root,a.hash_models)
    for kind,checks in report['checks'].items():
        print(f'\n{kind.upper()}')
        for x in checks:
            print(f"{'PASS' if x['pass'] else 'MISSING'}  {x['name']}")
            if x['missing']:print('   ' + ', '.join(x['missing']))
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('\nSaved',a.out)
    print('Required checks:', 'PASS' if report['required_pass'] else 'INCOMPLETE')

if __name__=='__main__':main()
