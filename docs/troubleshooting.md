# Troubleshooting

- **`No module named 'recyclevision'`**: from repository root run `pip install -e ".[app,dev,notebooks]"` in your active virtual environment.
- **`No module named 'pycocotools'`**: Use `pip install -e ".[coco]"` for faster official COCO decoding. The project includes a slower pure-NumPy RLE fallback.
- **`No module named 'segment_anything'`**: install official SAM as documented in the README. This is needed only for SAM modes.
- **`Missing SAM checkpoint`**: download Meta's ViT-B `.pth` file and point `--checkpoint` or sidebar to its local path.
- **CUDA not available**: install an appropriate supported PyTorch version following https://pytorch.org/get-started/locally/, or use `--device cpu` (slow for SAM).
- **CUDA out of memory**: set `--max-side 512` or `768`, limit number of images, reduce SAM automatic generator `--points-per-side` to 8. Avoid concurrent large GPU runs.
- **`Image ... not found`**: specify `--images` as the *extracted dataset root*. `inspect_dataset.py` prints exact split paths and first image status.
- **RLE decoding errors**: verify annotation file really is COCO instance segmentation; binary RLE requires pycocotools. Inspect dataset shape metadata.
- **Low IoU**: inspect mask orientation, XYWH→XYXY conversion, image/mask resize mapping, prompt type, occlusion. First run the synthetic demo and tests.
- **Streamlit doesn't show metric**: uploaded images have no ground truth; select an annotated image for IoU/Dice.
- **No saved result preview**: pass a positive `--save-previews` during benchmark. The worst examples might not be among the first selected preview objects.
- **User-drawn boxes**: v1 has numeric XYXY controls and dataset annotation selection, not a drag-to-draw canvas. This avoids a brittle frontend dependency, and can be enhanced later.
