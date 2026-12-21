# StreamVGGT @ 05682bc and CUT3R/TTT3R @ edd6d8c in one environment, for the per-user recon workers.
# `./reproduce.sh build` builds it from the repository root, with the curope sources as a named build context:
#   docker build --build-arg TORCH_CUDA_ARCH_LIST=<compute capability> \
#     --build-context curope=third_party/TTT3R/src/croco/models/curope \
#     -t recon:05682bc-edd6d8c -f docker/recon/Dockerfile docker/recon
# TORCH_CUDA_ARCH_LIST is the GPU's compute capability, read from nvidia-smi; the default 8.9 is the RTX 6000 Ada.
# A copy of the image built on that GPU (id adddf97cd384) is saved as third_party/images/recon-05682bc-edd6d8c.tar,
# in case the CUDA 12.1.1 base tag is withdrawn: `docker load -i` it.
# Both authors use Python 3.11; torch 2.3.1 is StreamVGGT's pin and CUDA 12.1 is TTT3R's, so the base is CUDA 12.1.1
# and nvcc matches the torch build that curope is compiled against.
# requirements.recon.txt is a full lock: `uv pip sync --strict` installs exactly it and fails on a missing dependency.
# The curope sources must match their sha256 at TTT3R edd6d8c, the audited commit; any other checkout fails the build.
# The image holds only the environment and the compiled curope kernel. Model code and weights are bind-mounted read-only
# at run time, with one repository's src/ on PYTHONPATH per container: both ship top-level dust3r and croco packages.
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04@sha256:7012e535a47883527d402da998384c30b936140c05e2537158c80b8143ee7425
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv venv --python 3.11.15 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
COPY requirements.recon.txt /opt/src/requirements.txt
RUN uv pip sync --python /opt/venv --strict /opt/src/requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
COPY --from=curope setup.py curope.cpp kernels.cu /opt/src/curope/
RUN printf '%s\n' \
      '7b85998c132be2ece2eef307d088355e73c39b326c874518862b34f1fd209057  setup.py' \
      'd715f5275600bc4f3f3fdc9aabec529a5954a9e6d161446346f580c68561927a  curope.cpp' \
      '0fbd53befc0a31b058a98dd081604ed23751ad5b88d1b1fce8d5ea7616512e75  kernels.cu' \
    | (cd /opt/src/curope && sha256sum -c -)
ARG TORCH_CUDA_ARCH_LIST=8.9
RUN cd /opt/src/curope \
 && TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST uv pip install --python /opt/venv --no-build-isolation --no-deps . \
 && cd / && rm -rf /opt/src/curope \
 && python -c "import torch, curope" \
 && uv pip freeze --python /opt/venv > /opt/freeze.txt
ENV HOME=/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPYCACHEPREFIX=/tmp/pycache
