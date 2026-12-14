# ReCoSplat (arXiv 2603.09968v2, 3DV 2027) @ 2aed81e, for G42 and G43 (experiments/stateful-recon/run_G43_whole-scene-step0.sh).
# Build from the repository root, with the pinned clone's lock files as the context (the runner's `build` does this):
#   docker build --build-arg TORCH_CUDA_ARCH_LIST=<compute capability> -t recosplat:2aed81e \
#     -f docker/recosplat/Dockerfile third_party/ReCoSplat
# The environment is the authors' uv.lock, installed with `uv sync --frozen` (Python 3.10.18, torch 2.5.1+cu121,
# gsplat 1.5.3, their diff-gaussian-rasterization-w-pose); only the environment goes into the image
# (--no-install-project), and the clone is bind-mounted read-only and put on PYTHONPATH at run time.
# The base is the recon image's (CUDA 12.1.1 devel, the authors' CUDA): diff-gaussian-rasterization is compiled at sync
# time, and gsplat compiles its kernels on first import, here at build time into /opt/torch_extensions, which is left
# writable because torch's loader takes a lock file there at every import (the container runs as the host user).
# G42 and G43 also render S2Tok's scenes with this gsplat, so one rasterizer scores both models.
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04@sha256:7012e535a47883527d402da998384c30b936140c05e2537158c80b8143ee7425
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
ARG TORCH_CUDA_ARCH_LIST=8.9
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PROJECT_ENVIRONMENT=/opt/venv \
    CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST TORCH_EXTENSIONS_DIR=/opt/torch_extensions
COPY pyproject.toml uv.lock .python-version /opt/src/
RUN cd /opt/src && uv sync --frozen --no-install-project
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN mkdir -p /opt/torch_extensions \
 && python -c "from gsplat.cuda._backend import _C; import diff_gaussian_rasterization, torch; assert _C is not None" \
 && chmod -R a+rwX /opt/torch_extensions \
 && uv pip freeze --python /opt/venv > /opt/freeze.txt
ENV HOME=/tmp HF_HUB_OFFLINE=1 PYTHONPYCACHEPREFIX=/tmp/pycache
