# One image, two targets: Hugging Face Spaces and Google Cloud Run.
#
# CPU-only torch on purpose. The model is ~35M parameters and runs fine on CPU,
# which is what keeps hosting free. The CUDA build would add ~2GB for nothing.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces runs containers as uid 1000. Cloud Run does not care, but running
# as a non-root user is good practice either way.
#
# The mkdir + chown before USER is not optional. `WORKDIR` creates its
# directory as ROOT even when it comes after `USER user`, so you end up with
# user-owned files inside a root-owned directory. Everything looks fine until
# a later step tries to CREATE something there, and then you get
# "PermissionError: [Errno 13] Permission denied: '/home/user/app'" from
# whatever unlucky command happened to be first.
RUN useradd -m -u 1000 user \
 && mkdir -p /home/user/app \
 && chown -R user:user /home/user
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

# --- bake the model into the image (Cloud Run) -----------------------------
# Cloud Run instances are ephemeral and scale to zero, so downloading 400MB of
# weights on every cold start would make the first request after idle painfully
# slow. Baking them in trades image size for cold-start latency, which is the
# right way round for a demo someone opens once.
#
# The download happens on Google's build machines, so the weights never cross
# your own connection — useful when huggingface.co is unreachable locally.
#
#     gcloud run deploy --build-arg LMM_MODEL_REPO=Lokizm/lmm-model ...
#
# Leave it empty and the image stays small; set LMM_HF_REPO at runtime instead
# to download at boot (what HF Spaces does).
# The repo id comes from a plain file, NOT a build argument.
#
# `gcloud run deploy --source` has no --build-arg, and --set-build-env-vars
# sets build *environment variables*, which a Dockerfile ARG never sees. The
# result is a silent no-op: the build succeeds, nothing is baked in, and the
# service boots with no model. A committed file works with every builder and
# is visible in the repo, so nobody has to remember a flag.
#
#     echo "Lokizm/lmm-model" > MODEL_REPO
#
# ARG still works if your builder supports it, and takes precedence.
ARG LMM_MODEL_REPO=""
RUN REPO="${LMM_MODEL_REPO}"; \
    if [ -z "$REPO" ] && [ -f MODEL_REPO ]; then REPO="$(tr -d '[:space:]' < MODEL_REPO)"; fi; \
    if [ -n "$REPO" ]; then \
      echo "baking in model from: $REPO" && \
      python -c "from huggingface_hub import snapshot_download; \
                 snapshot_download('$REPO', local_dir='out/run1')" && \
      ls -lh out/run1 out/run1/tokenizer ; \
    else \
      echo "NO MODEL BAKED IN — create a MODEL_REPO file or set LMM_HF_REPO at runtime" ; \
    fi

# Do NOT set `ENV PORT` here.
#
# Cloud Run injects PORT=8080, but an ENV baked into the image wins over it —
# so the app binds 7860, Cloud Run health-checks 8080, and you get
# "the container failed to start and listen on the port defined by PORT",
# which reads like a networking fault and is nothing of the kind.
#
# With no ENV: Cloud Run sets PORT=8080 and we use it; HF Spaces sets nothing
# and we fall back to 7860. One CMD, both platforms, no image-level default.
EXPOSE 7860
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
