# Deployment and operational scope

RecycleVision is a **production-style prototype**, not a validated industrial control device. It lacks 24/7 camera ingestion, visual inspection safety certification, robotic PLC integration, user auth, fleet monitoring, and recycling-material identification.

## Local demo (recommended)

```
pip install -e ".[app]"
streamlit run app/main.py
```

If SAM is available, supply the checkpoint path in the sidebar. The Streamlit app caches SAM model objects with `st.cache_resource`; the adapter protects image encoding/inference with a lock for concurrent sessions. In this version, SAM's image embedding is retained only for the same image object during an inference run; it is not a cross-session embedding cache. Large images and multiple simultaneous users will require more thoughtful memory management.

## CLI benchmark automation

Prefer a GPU-enabled local machine or Colab for SAM. Run the batch command in a dedicated environment and serve the saved `metrics.csv`/preview files through Streamlit. This avoids maintaining a continuously running GPU backend.

## Container

The provided Dockerfile runs the **classical** demo only by default. It does not package SAM checkpoints or NVIDIA drivers. Mount dataset and results directories to preserve outputs. Production GPU deployment would need a compatible NVIDIA container runtime, a pinned CUDA/PyTorch base image, and an actual accelerator.

## Data governance

- No dataset/checkpoint assets are committed.
- Check PackWISE data license and metadata; cite the dataset in research or public demos.
- Keep image uploads local unless you add explicit retention/deletion and privacy rules.
- Avoid unsupported real-time sorting and safety claims.
