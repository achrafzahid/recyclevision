from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
# The evaluation script imports optional Ultralytics: don't require it for standard tests.


def test_math_contract():
    from rv_transfer_common import iou_dice
    a=np.zeros((5,5),bool);a[:3,:3]=True
    b=np.zeros((5,5),bool);b[:2,:2]=True
    assert abs(iou_dice(a,b)[0]-4/9)<1e-6


def test_one_to_one_matching_and_missed_objects():
    from evaluate_automatic import match_instances
    a=np.zeros((20,20),bool);a[1:7,1:7]=1
    b=np.zeros((20,20),bool);b[12:18,12:18]=1
    exact=match_instances([a],[a,b],threshold=.5)
    assert exact['tp']==1 and exact['fp']==0 and exact['fn']==1
    assert exact['mean_tp_iou']==1.
    missing=match_instances([], [a,b])
    assert missing['tp']==0 and missing['fn']==2
    extra=match_instances([a,a], [a])
    assert extra['tp']==1 and extra['fp']==1
