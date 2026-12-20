"""Test our SAM API adapter without requiring model weights or a GPU."""
import sys
import types
import numpy as np
from recyclevision.segmentation import sam_engine


def test_sam_box_adapter_api_and_encoder_reuse(monkeypatch):
    class FakePredictor:
        def __init__(self, model):
            self.encode_calls = 0
            self.image = None
        def set_image(self, image):
            self.encode_calls += 1
            self.image = image
        def predict(self, box, multimask_output):
            assert box.shape == (4,)
            assert multimask_output is False
            mask = np.zeros(self.image.shape[:2], dtype=bool)
            mask[3:7, 4:9] = True
            return mask[None], np.array([.9]), None
    monkeypatch.setitem(sys.modules, "segment_anything", types.SimpleNamespace(SamPredictor=FakePredictor))
    monkeypatch.setattr(sam_engine, "_load_model", lambda *args: (object(), "cpu"))
    model = sam_engine.SamBoxSegmenter(checkpoint="not_downloaded_in_mock.pth")
    image = np.zeros((16, 20, 3), np.uint8)
    model.prepare_image(image)
    model.prepare_image(image)
    prediction = model.segment(image, (1, 1, 10, 10))
    assert prediction.dtype == bool and prediction.shape == (16, 20)
    assert prediction[4, 6]
    assert model._predictor.encode_calls == 1
