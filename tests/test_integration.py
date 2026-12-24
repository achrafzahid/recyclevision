from pathlib import Path
import json
import pandas as pd

from recyclevision.data.coco_loader import CocoDataset, find_coco_files
from recyclevision.evaluation.benchmark import BenchmarkConfig, run_benchmark


def test_synthetic_data_decoding_and_benchmark(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_synthetic_demo.py"
    spec = importlib.util.spec_from_file_location("synthetic_demo", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = module.make_demo(tmp_path / "fake", count=2)
    jsons = find_coco_files(demo)
    assert len(jsons) == 1
    data = CocoDataset(jsons[0], demo)
    img = data.load_image(data.image_ids()[0])
    targets = data.targets(data.image_ids()[0])
    assert img.shape == (360, 560, 3)
    assert len(targets) >= 3
    assert targets[0].mask.dtype == bool
    assert targets[0].mask.any()
    output = tmp_path / "results"
    df = run_benchmark(BenchmarkConfig(
        annotations=str(jsons[0]), images=str(demo), output=str(output),
        methods=("grabcut", "box_otsu"), limit_images=1,
        max_objects_per_image=2, save_previews=1, max_side=256,
    ))
    assert len(df) == 4
    assert (df["status"] == "ok").all()
    assert ((df["iou"] >= 0) & (df["iou"] <= 1)).all()
    assert (output / "metrics.csv").is_file()
    assert (output / "summary.json").is_file()
    assert len(list((output / "previews").glob("*.png"))) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["successful_predictions"] == 4
