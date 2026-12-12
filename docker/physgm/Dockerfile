FROM deformable-physgaussian:cu128

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    TORCH_CUDA_ARCH_LIST=7.5 \
    CUDA_HOME=/usr/local/cuda \
    HF_HOME=/workspace/cache/huggingface \
    XDG_CACHE_HOME=/workspace/cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglu1-mesa \
    && rm -rf /var/lib/apt/lists/*

# Keep the CUDA 12.8 / PyTorch 2.7.1 stack from the verified PhysGaussian image.
# xformers 0.0.31 is the matching PyTorch 2.7.1 release; PhysGM's remaining
# packages are inference dependencies only.
RUN python3 -m pip install --upgrade pip setuptools wheel \
    && python3 -m pip install --no-deps xformers==0.0.31 \
    && python3 -m pip install \
        easydict==1.13 \
        einops==0.8.0 \
        imageio==2.37.0 \
        kiui==0.2.18 \
        kornia==0.7.3 \
        lpips==0.1.4 \
        matplotlib==3.7.5 \
        opencv-python-headless==4.10.0.84 \
        packaging==24.2 \
        PyYAML==6.0.2 \
        scikit-image==0.21.0 \
        scikit-learn==1.3.2 \
        tensorboard==2.20.0 \
        termcolor==2.4.0 \
        transformers==4.57.1 \
        typing_extensions==4.15.0 \
        wandb==0.19.1 \
    && python3 -m pip install gsplat \
    && python3 -m pip check

WORKDIR /workspace/PhysGM

ENV PYTHONPATH=/workspace/PhysGM/gaussian-splatting:/workspace/PhysGM

ENTRYPOINT ["python3"]
