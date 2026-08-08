# Hugging Face Spaces (Docker SDK). Also runs locally:
#     docker build -t lmm . && docker run -p 7860:7860 -e LMM_HF_REPO=you/lmm-model lmm
#
# CPU-only torch on purpose. The model is ~25M parameters and runs fine on CPU,
# which is what makes a free Space viable. The CUDA build would add ~2GB to the
# image for nothing.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git \
    && rm -rf /var/lib/apt/lists/*

# Spaces runs containers as uid 1000. Writing as root here would leave the HF
# cache unwritable at runtime, and the model download would fail at boot.
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user \
        torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt \
 && pip install --no-cache-dir --user huggingface_hub

COPY --chown=user . .

# Set LMM_HF_REPO in the Space's Settings -> Variables to point at your model
# repo. Without it the app still starts and serves the UI, but generation 503s.
ENV LMM_CKPT=out/run1/last.pt

EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
