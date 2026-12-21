# S2Tok (Applied Intuition, arXiv 2610.08978) @ 96e8f58, for G42 and G43 (experiments/stateful-recon/run_G43_whole-scene-step0.sh).
# Build from the repository root (the runner's `build` does this):
#   docker build -t s2tok:96e8f58 -f docker/s2tok/Dockerfile docker/s2tok
# Upstream asks for Python 3.11 and torch >= 2.5 with unpinned requirements (requirements.txt); requirements.s2tok.txt
# is their lock, made with
#   uv pip compile third_party/S2Tok/requirements.txt -c <(echo torch==2.5.1) --python-version 3.11 \
#     --python-platform x86_64-manylinux_2_28 --extra-index-url https://download.pytorch.org/whl/cu124 \
#     --index-strategy unsafe-best-match --no-header --no-annotate
# and installed exactly. S2Tok compiles nothing (all attention is torch SDPA), so the base only needs CUDA 12.4 to match
# the torch build; it is the StreamSplat image's base, already on this machine. libGL is for opencv-python.
# The image holds only the environment: code, weights and outputs are bind-mounted read-only at run time.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04@sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv venv --python 3.11.15 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
COPY requirements.s2tok.txt /opt/src/requirements.txt
RUN uv pip sync --python /opt/venv --strict /opt/src/requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match \
 && python -c "import torch, numpy, einops, PIL, cv2" \
 && uv pip freeze --python /opt/venv > /opt/freeze.txt
ENV HOME=/tmp HF_HUB_OFFLINE=1 PYTHONPYCACHEPREFIX=/tmp/pycache
