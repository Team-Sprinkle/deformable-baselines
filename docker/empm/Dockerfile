FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04@sha256:4a801ef9232d2b05e69df4eb8aa054dbbe2824e5499e1e6e857320bb01ac41a9

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 \
    TORCH_CUDA_ARCH_LIST=12.0 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip python3.10-dev git build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3.10 -m pip install --upgrade pip==25.2 \
    && python3.10 -m pip install torch==2.8.0 torchvision==0.23.0 \
       --index-url https://download.pytorch.org/whl/cu128 \
    && python3.10 -m pip install warp-lang==1.8.1 numpy==1.26.4 \
       jaxtyping==0.3.2 tqdm==4.67.1 matplotlib==3.10.5 pyvista==0.49.0
WORKDIR /workspace/empm
