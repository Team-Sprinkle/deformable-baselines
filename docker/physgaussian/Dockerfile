FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST=7.5 \
    CUDA_HOME=/usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ffmpeg \
        git \
        libgl1 \
        libglib2.0-0 \
        ninja-build \
        python3 \
        python3-dev \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip setuptools wheel \
    && python3 -m pip install \
        torch==2.7.1 \
        torchvision==0.22.1 \
        --index-url https://download.pytorch.org/whl/cu128

RUN python3 -m pip install \
        h5py==3.11.0 \
        imageio-ffmpeg==0.6.0 \
        numpy==1.26.4 \
        opencv-python-headless==4.10.0.84 \
        Pillow==10.4.0 \
        plyfile==1.1 \
        PyMCubes==0.1.6 \
        scipy==1.14.1 \
        taichi==1.7.4 \
        tqdm==4.67.1 \
        warp-lang==1.6.2

COPY gaussian-splatting/submodules/diff-gaussian-rasterization /tmp/diff-gaussian-rasterization
COPY gaussian-splatting/submodules/simple-knn /tmp/simple-knn

RUN sed -i '1i#include <cfloat>' /tmp/simple-knn/simple_knn.cu

RUN python3 -m pip install --no-build-isolation /tmp/diff-gaussian-rasterization \
    && python3 -m pip install --no-build-isolation /tmp/simple-knn \
    && rm -rf /tmp/diff-gaussian-rasterization /tmp/simple-knn

COPY . /opt/PhysGaussian
WORKDIR /opt/PhysGaussian

ENV PYTHONPATH=/opt/PhysGaussian/gaussian-splatting:/opt/PhysGaussian

ENTRYPOINT ["python3"]
