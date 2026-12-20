# CPU-only reproducible demo image. Install SAM dependencies/checkpoints separately for GPU use.
FROM python:3.11-slim
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src/ src/
COPY app/ app/
COPY scripts/ scripts/
RUN pip install --no-cache-dir -e '.[app]'
EXPOSE 8501
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501"]
