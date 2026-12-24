import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_automatic_test import compare
from release_audit import audit

class TestSummary(unittest.TestCase):
    def test_summary_labels(self):
        m={'images':88,'tp':2,'fp':1,'fn':1,'precision_at_mask_iou_threshold':2/3,
           'recall_at_mask_iou_threshold':2/3,'f1_at_mask_iou_threshold':2/3,
           'mean_gt_best_iou_including_misses':.8,'median_inference_ms_per_image':5}
        cfg={'split':'test','imgsz':640,'max_side':1024,'conf':.25,'iou_threshold':.5,'max_images':0}
        rows=compare({'config':cfg,'summary':{'YOLO_trained':m}},
                     {'config':cfg,'summary':{'YOLO_trained':m,'YOLO_boxes_SAM_original':m}})
        self.assertEqual([r['method'] for r in rows],['YOLO_COCO_pretrained','YOLO_PackWISE_trained','YOLO_boxes_SAM_original'])
    def test_mismatched_settings_fail(self):
        cfg={'split':'test','imgsz':640}
        with self.assertRaises(ValueError):
            compare({'config':cfg,'summary':{}},{'config':{'split':'test','imgsz':512},'summary':{}})
    def test_audit_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(audit(Path(folder))['required_pass'])

if __name__=='__main__':unittest.main()
