# StreamSplat (DSL-Lab, ICLR 2026, arXiv 2506.08862) @ 5d686e9, for the capacity study (LOG G4-G7).
# Build from the repository root, with the pinned clone as the context:
#   docker build -t streamsplat:5d686e9 -f docker/streamsplat/Dockerfile third_party/StreamSplat
# (reproduce.sh build does this). TORCH_CUDA_ARCH_LIST is the GPU's compute capability; 8.9 is the RTX 6000 Ada.
# Pins come from the clone's environment.yml (python 3.9.12, torch 2.4.1+cu124, 151 pip pins);
# all of them are kept (xformers too: the vendored DINOv2 layers use it when importable), and jaxtyping 0.2.36 is added
# (imported by utils/metrics.py, missing there).
# The image holds only the environment: code, weights and outputs are bind-mounted at run time.
#
# A GPU the pinned torch does not know (Blackwell, compute 12.0: torch 2.4.1+cu124 has no kernels for it) needs a newer
# CUDA base and torch. The three build args below default to the pinned environment, so a plain build is unchanged; set
# all three for another CUDA, and tag the image apart (bench/capacity.py and reproduce.sh read STREAMSPLAT_IMAGE):
#   docker build -t streamsplat:5d686e9-cu128 -f docker/streamsplat/Dockerfile third_party/StreamSplat \
#     --build-arg CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04 --build-arg TORCH_INDEX=cu128 \
#     --build-arg TORCH_OVERRIDE="torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 triton==3.3.1" \
#     --build-arg TORCH_CUDA_ARCH_LIST=12.0
# With TORCH_OVERRIDE set, the 17 pins bound to CUDA 12.4 (torch, torchvision, torchaudio, triton, xformers and the
# nvidia-*-cu12 libraries) are dropped from environment.yml's list and TORCH_OVERRIDE's specs installed instead, and so
# are sympy (1.13.1; torch 2.7 needs >= 1.13.3) and typing-extensions (4.9.0; >= 4.10), pure-Python utilities the
# resolver then picks; the other 132 pins stay. No xformers on Blackwell: 0.0.31's flash-attention kernel fails there
# ("CUDA error ... flash_fwd_launch_template.h: invalid argument"), and the vendored DINOv2 layers fall back to
# PyTorch's attention when xformers is not importable (encoders/dinov2/layers/attention.py), so that image's
# attention runs on another code path than the Ada's: one more reason the smoke check must agree with G8. Such an image is another environment: reproduce.sh smoke (G8's quality on two sequences) must agree
# with G8 before its numbers mean anything, and every run's meta.json records the image and the GPU (G44, meow4).
ARG CUDA_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04@sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5
FROM $CUDA_IMAGE
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv venv --python 3.9.12 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
COPY environment.yml /opt/src/environment.yml
ARG TORCH_INDEX=cu124
ARG TORCH_OVERRIDE=""
RUN sed -n '/- pip:/,$p' /opt/src/environment.yml | sed -n 's/^ *- //p' | grep -v -e '^pip:' \
      > /opt/src/requirements.txt \
 && if [ -n "$TORCH_OVERRIDE" ]; then \
      grep -v -E '^(torch|torchvision|torchaudio|triton|xformers|nvidia-[a-z0-9-]+-cu12|sympy|typing-extensions)==' /opt/src/requirements.txt \
        > /opt/src/requirements.override.txt \
      && printf '%s\n' $TORCH_OVERRIDE >> /opt/src/requirements.override.txt \
      && mv /opt/src/requirements.override.txt /opt/src/requirements.txt; \
    fi \
 && uv pip install --python /opt/venv -r /opt/src/requirements.txt jaxtyping==0.2.36 \
      --extra-index-url https://download.pytorch.org/whl/$TORCH_INDEX --index-strategy unsafe-best-match
COPY submodules/diff-gaussian-rasterization-orth /opt/src/diff-gaussian-rasterization-orth
ARG TORCH_CUDA_ARCH_LIST=8.9
RUN cd /opt/src/diff-gaussian-rasterization-orth \
 && TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST uv pip install --python /opt/venv --no-build-isolation . \
 && uv pip freeze --python /opt/venv > /opt/freeze.txt
