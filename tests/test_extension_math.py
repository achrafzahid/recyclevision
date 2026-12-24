from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import cv2
import numpy as np
from rv_transfer_common import box_xyxy, iou_dice
from export_packwise_yolo import mask_to_polygon
from compare_guided_models import summarize
import pandas as pd


def test_box_conversion():
    ann={'bbox':[20,30,50,10]}
    assert box_xyxy(ann,.5,.5,100,100).tolist()==[10.,15.,35.,20.]


def test_iou_dice_exact():
    mask=np.array([[0,1],[1,1]],dtype=bool)
    assert iou_dice(mask,mask)==(1.,1.)
    assert iou_dice(np.zeros_like(mask),mask)==(0.,0.)


def test_polygon_normalization():
    m=np.zeros((100,200),np.uint8)
    cv2.rectangle(m,(30,20),(90,80),1,-1)
    p=mask_to_polygon(m)
    assert p is not None and len(p)>=3
    assert np.all((p>=0)&(p<=1))


def test_guided_pairing():
    b=pd.DataFrame([
        {'split':'val','image_id':1,'annotation_id':2,'method':'SAM','iou':.9},
        {'split':'val','image_id':1,'annotation_id':2,'method':'GrabCut','iou':.6},
        {'split':'val','image_id':2,'annotation_id':3,'method':'SAM','iou':.7},
        {'split':'val','image_id':2,'annotation_id':3,'method':'GrabCut','iou':.5},
    ])
    f=pd.DataFrame([
        {'split':'val','image_id':2,'annotation_id':3,'method':'SAM_finetuned','iou':.8},
        {'split':'val','image_id':1,'annotation_id':2,'method':'SAM_finetuned','iou':.95},
    ])
    pairs,metrics=summarize(b,f)
    assert len(pairs)==2
    assert metrics['finetuned_wins']==2
    assert abs(metrics['mean_iou_gain_vs_original_sam']-.075)<1e-6
