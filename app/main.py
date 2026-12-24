"""RecycleVision Streamlit dashboard. Run: streamlit run app/main.py"""
from __future__ import annotations
import sys
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from recyclevision.data.coco_loader import CocoDataset
from recyclevision.evaluation.metrics import evaluate_mask
from recyclevision.geometry import clip_box, resize_image, resize_mask, scale_box
from recyclevision.segmentation.classical import BoxOtsuSegmenter, GrabCutSegmenter
from recyclevision.visualization import draw_box, overlay_mask

st.set_page_config(page_title="RecycleVision", layout="wide", page_icon="♻️")
st.title("♻️ RecycleVision")
st.caption("Zero-shot industrial object segmentation • SAM vs classical computer vision")


@st.cache_resource(show_spinner="Loading SAM ViT checkpoint …")
def cached_sam(checkpoint: str, device: str, model_type: str):
    from recyclevision.segmentation.sam_engine import SamBoxSegmenter
    engine = SamBoxSegmenter(checkpoint=checkpoint, device=device, model_type=model_type)
    return engine


@st.cache_resource(show_spinner=False)
def cached_dataset(annotation_file: str, image_folder: str):
    return CocoDataset(annotation_file, image_folder or None)


@st.cache_data(show_spinner=False)
def load_rgb_from_path(path: str):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


with st.sidebar:
    st.header("Workspace")
    page = st.radio("Choose view", ["Explore", "Benchmark", "Failures"])
    st.divider()
    ann_path = st.text_input("COCO annotation JSON", "data/demo/annotations.json")
    images_path = st.text_input("Images root", "data/demo")
    checkpoint = st.text_input("SAM checkpoint (.pth)", "checkpoints/sam_vit_b_01ec64.pth")
    device = st.selectbox("SAM device", ["auto", "cpu", "cuda", "mps"])
    max_side = st.select_slider("Longest image side", [512, 768, 1024, 1536], value=1024)


def get_data():
    if Path(ann_path).is_file():
        try:
            return cached_dataset(str(Path(ann_path).resolve()), str(Path(images_path).resolve()))
        except Exception as exc:
            st.error(f"Cannot open annotations: {exc}")
    return None


if page == "Explore":
    dataset = get_data()
    uploaded = st.file_uploader("Or upload an image (PNG/JPEG)", type=["png", "jpg", "jpeg"])
    selected_target = None
    if uploaded is not None:
        content = np.frombuffer(uploaded.read(), np.uint8)
        bgr = cv2.imdecode(content, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("Invalid image file"); st.stop()
        original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        st.info("Uploaded images have no ground truth: segmentation works, IoU/Dice are unavailable.")
    elif dataset is not None:
        ids = dataset.image_ids()
        if not ids:
            st.warning("No annotated images in this dataset"); st.stop()
        image_id = st.selectbox("Dataset image", ids, format_func=lambda i: f"{i}: {dataset.images[i]['file_name']}")
        original = load_rgb_from_path(str(dataset.find_image(image_id)))
    else:
        st.info("Generate demo data with `python scripts/make_synthetic_demo.py` or enter PackWISE paths in the sidebar.")
        st.stop()

    image, sx, sy = resize_image(original, max_side)
    h, w = image.shape[:2]
    if uploaded is None and dataset is not None:
        refs = [ann for ann in dataset.by_image.get(image_id, []) if not ann.get("iscrowd", 0)]
        if refs:
            picked = st.selectbox("Reference object (box prompt)",
                                  list(range(len(refs))),
                                  format_func=lambda idx: f"ID {refs[idx]['id']} — "
                                         + dataset.categories.get(int(refs[idx].get('category_id', -1)), "unlabeled"))
            selected_target = dataset.get_target(image_id, int(refs[picked]["id"]))
            initial = clip_box(scale_box(selected_target.box, sx, sy), w, h)
        else:
            initial = (w*.2, h*.2, w*.8, h*.8)
    else:
        initial = (w*.2, h*.2, w*.8, h*.8)
    st.markdown("**Prompt coordinates (XYXY)** — edit the box numerically. The dataset object selector fills the reference box automatically.")
    coords = st.columns(4)
    vals = []
    for col, (label, initial_value, limit) in zip(coords, [("x1", initial[0], w-1), ("y1", initial[1], h-1),
                                                            ("x2", initial[2], w), ("y2", initial[3], h)]):
        with col:
            vals.append(st.number_input(label, min_value=0, max_value=int(limit),
                                        value=int(round(initial_value)), step=1,
                                        key=f"{label}_{uploaded.name if uploaded else str(image_id)+'_'+str(selected_target.annotation_id if selected_target else 0)}"))
    try:
        box = clip_box(vals, w, h)
    except ValueError as exc:
        st.error(str(exc)); st.stop()
    methods = st.multiselect("Methods", ["SAM", "GrabCut", "Box-guided Otsu"],
                             default=["GrabCut", "Box-guided Otsu"])
    st.image(draw_box(image, box), caption=f"RGB image ({w} × {h}) and box prompt", use_container_width=True)
    if st.button("Run comparison", type="primary"):
        if not methods:
            st.warning("Select at least one method")
        else:
            outputs = {}
            for method in methods:
                try:
                    if method == "SAM":
                        if not Path(checkpoint).is_file():
                            raise FileNotFoundError("Download the official SAM checkpoint and specify its path in the sidebar")
                        engine = cached_sam(str(Path(checkpoint).resolve()), device, "vit_b")
                    else:
                        engine = GrabCutSegmenter() if method == "GrabCut" else BoxOtsuSegmenter()
                    started = time.perf_counter()
                    mask = engine.segment(image, box)
                    ms = (time.perf_counter()-started)*1000
                    outputs[method] = (mask, ms)
                except Exception as exc:
                    st.error(f"{method}: {exc}")
            gt = resize_mask(selected_target.mask, (h, w)) if selected_target is not None else None
            columns = st.columns(max(1, len(outputs)))
            for col, (method, (mask, ms)) in zip(columns, outputs.items()):
                with col:
                    st.subheader(method)
                    st.image(overlay_mask(image, mask), use_container_width=True)
                    st.caption(f"Elapsed: {ms:.1f} ms (first SAM call includes encoding and model setup)")
                    if gt is not None:
                        stats = evaluate_mask(mask, gt)
                        st.write(f"IoU **{stats['iou']:.3f}** | Dice **{stats['dice']:.3f}**")
            if gt is not None:
                st.image(overlay_mask(image, gt, (55, 180, 240)), caption="Annotated ground truth", use_container_width=True)
            st.caption("This is box-guided segmentation. Dataset ground-truth boxes are oracle prompts, not autonomous detections.")

elif page == "Benchmark":
    st.subheader("Benchmark results")
    path = st.text_input("metrics.csv", "results/guided/metrics.csv")
    if not Path(path).is_file():
        st.info("No benchmark CSV yet. Run `python -m recyclevision.evaluation.benchmark --annotations ... --images ...`. ")
    else:
        df = pd.read_csv(path)
        successful = df[df["status"] == "ok"].copy()
        st.metric("Successful predictions", len(successful))
        st.metric("Failures", int((df["status"] == "error").sum()))
        if not successful.empty:
            grouped = successful.groupby("method")[["iou", "dice", "predict_ms"]].mean().round(3)
            st.dataframe(grouped, use_container_width=True)
            st.bar_chart(grouped[["iou", "dice"]])
            st.subheader("Results table")
            st.dataframe(successful, use_container_width=True)
            st.download_button("Export metrics CSV", successful.to_csv(index=False), "recyclevision_metrics.csv", "text/csv")
        else:
            st.warning("CSV has no successful metrics")

else:
    st.subheader("Failure inspection")
    path = st.text_input("metrics.csv", "results/guided/metrics.csv", key="failure_csv")
    if not Path(path).is_file():
        st.info("Run the benchmark to create failure records.")
    else:
        df = pd.read_csv(path)
        success = df[df["status"] == "ok"]
        if success.empty:
            st.info("No successful segmentation rows")
        else:
            method = st.selectbox("Method", sorted(success["method"].unique()))
            subset = success[success["method"] == method].nsmallest(25, "iou")
            st.dataframe(subset[["image_id", "annotation_id", "category", "iou", "dice", "gt_area_px"]],
                         use_container_width=True)
            folder = Path(path).parent / "previews"
            if folder.exists():
                files = list(folder.glob("*.png"))
                if files:
                    chosen = st.selectbox("Saved comparison", files, format_func=lambda f: f.name)
                    st.image(str(chosen), use_container_width=True)
            st.caption("The table ranks low-IoU predictions. Saved preview availability depends on --save-previews.")
