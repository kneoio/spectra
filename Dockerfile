FROM python:3.14-slim

# ffmpeg supplies the `ffprobe` binary used by the AI-metadata scan, plus audio
# codecs; curl is used by ensure_models() as the model-download fallback;
# rubberband-cli backs render.py's keylock time-stretch.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg curl ca-certificates rubberband-cli \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer — cached unless the lockfile changes. The stems extra adds
# CPU PyTorch, Demucs (stems.py) and faster-whisper (language.py), about 1 GB.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --extra stems

# Demucs' htdemucs weights (~80 MB), baked in so the first stem split needs no download.
ENV TORCH_HOME=/opt/torch
RUN /app/.venv/bin/python -c "from demucs.pretrained import get_model; get_model('htdemucs')"

# Whisper weights for the sung language (language.py, ~1.6 GB), baked in likewise.
ENV HF_HOME=/opt/hf
RUN /app/.venv/bin/python -c "from faster_whisper import download_model; download_model('large-v3-turbo')"

# App source + baked-in TF models (~23 MB). Any missing model is fetched at
# startup by ensure_models() as a fallback.
COPY . .

ENV PATH="/app/.venv/bin:$PATH"
ENV FORWARDED_ALLOW_IPS=*
ENV SPECTRA_RESUME_ANALYSES=1
EXPOSE 38795

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "38795"]
