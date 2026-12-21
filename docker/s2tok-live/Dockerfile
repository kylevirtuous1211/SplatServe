# The live server with S2Tok (bench/live.sh --model s2tok): S2Tok's runtime (torch 2.5.1, numpy, einops, pillow, as the
# s2tok image of G43) plus the server's own pins from the recon image (torchvision for JPEG decoding, imageio and
# imageio-ffmpeg for the warm-up clip, websockets 12.0). Build from the repository root:
#   docker build -t s2tok-live:96e8f58 -f docker/s2tok-live/Dockerfile docker/s2tok-live
# requirements.s2tok-live.txt is the full lock, made with
#   uv pip compile <(printf 'torch==2.5.1\ntorchvision==0.20.1\nnumpy\neinops\npillow\nimageio==2.36.0\nimageio-ffmpeg==0.5.1\nwebsockets==12.0\n') \
#     --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
#     --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match --no-header --no-annotate
# The image holds only the environment: the repository, the S2Tok clone and the weights are bind-mounted read-only.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04@sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv venv --python 3.11.15 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
COPY requirements.s2tok-live.txt /opt/src/requirements.txt
RUN uv pip sync --python /opt/venv --strict /opt/src/requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match \
 && python -c "import torch, torchvision, imageio, imageio_ffmpeg, websockets, einops, PIL" \
 && uv pip freeze --python /opt/venv > /opt/freeze.txt
ENV HOME=/tmp HF_HUB_OFFLINE=1 PYTHONPYCACHEPREFIX=/tmp/pycache
