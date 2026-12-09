# Project container: NVIDIA's PyTorch image (CUDA-enabled torch for arm64 and amd64)
# plus the project's Python dependencies. The repo is bind-mounted at run time by
# scripts/docker_run.sh, so code edits never need a rebuild; only pyproject.toml changes do.
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace/vncult

# Pin the torch stack that ships with the image, so pip fails loudly instead of
# replacing NVIDIA's CUDA build with a generic wheel from PyPI.
RUN pip list --format=freeze \
      | grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton)==' > /opt/torch-pins.txt \
    && echo "Pinned from base image:" && cat /opt/torch-pins.txt

# Install dependencies from pyproject.toml alone (with a stub package), so this layer
# stays cached until the dependency list changes.
COPY pyproject.toml ./
RUN mkdir -p src/vncult && touch src/vncult/__init__.py \
    && pip install --constraint /opt/torch-pins.txt -e ".[dev]"

COPY src ./src

CMD ["bash"]
