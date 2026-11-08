# Build the CUDA extensions from pinned source without carrying source build trees
# into the runnable image. The parent image supplies PyTorch 2.8/CUDA 12.8 and
# the Gaussian rasterizer/simple-knn CUDA extensions used by SoMA.
FROM deformable-empm:dev-cu128 AS base
ENV CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4

FROM base AS mmcv-builder
ENV MMCV_WITH_OPS=1 FORCE_CUDA=1
COPY docker/soma/mmcv-full-1.7.2 /opt/mmcv-full-1.7.2
RUN python3.10 -m pip wheel --no-deps --no-build-isolation \
    --wheel-dir /opt/wheels /opt/mmcv-full-1.7.2

FROM base AS dgl-builder
COPY docker/soma/dgl-src /opt/dgl
RUN python3.10 -m pip install --no-cache-dir 'cmake==3.31.10' 'Cython==0.29.37'
RUN cmake -S /opt/dgl -B /opt/dgl/build \
    -DBUILD_TYPE=release -DUSE_CUDA=ON \
    -DCUDA_ARCH_NAME=Manual -DCUDA_ARCH_BIN=120 -DCUDA_ARCH_PTX=120 \
    -DBUILD_GRAPHBOLT=OFF -DBUILD_SPARSE=OFF -DBUILD_TORCH=OFF \
    -DBUILD_CPP_TEST=OFF -DUSE_LIBXSMM=OFF \
    -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda \
    && cmake --build /opt/dgl/build -j 4
RUN python3.10 -m pip wheel --no-deps --no-build-isolation \
    --wheel-dir /opt/wheels /opt/dgl/python

FROM base AS runtime
RUN python3.10 -m pip install --no-cache-dir \
    'addict==2.4.0' 'yapf==0.40.1' 'opencv-python==4.9.0.80' 'PyYAML==6.0.3' \
    'scipy==1.15.3' 'networkx==3.4.2' 'requests==2.32.5' \
    'tqdm==4.67.1' 'psutil==7.1.3' \
    'pandas==2.3.3' 'pydantic==2.12.4' \
    'point-cloud-utils==0.34.0' 'plyfile==1.1.3' 'einops==0.8.1' \
    'h5py==3.15.1' 'imageio==2.37.0' 'joblib==1.5.2' \
    'kornia==0.8.2' 'mediapy==1.2.4' 'decord==0.6.0' \
    'tensorboard==2.20.0' 'wandb==0.22.3' 'scikit-learn==1.7.2'
COPY --from=mmcv-builder /opt/wheels/ /opt/wheels/
COPY --from=dgl-builder /opt/wheels/ /opt/wheels/
# DGL v2.4 advertises torch<=2.4 but its pinned source build was verified here
# with PyTorch 2.8/CUDA 12.8; install local wheels without dependency solving.
RUN python3.10 -m pip install --no-cache-dir --no-deps /opt/wheels/*.whl \
    && rm -rf /opt/wheels
COPY SoMA /workspace/SoMA
COPY docker/soma/gaussian-python /workspace/gaussian-splatting
COPY docker/soma/compat/pooling.py /workspace/SoMA/mmgs/models/utils/pooling.py
COPY docker/soma/compat/gaussian_model.py /workspace/gaussian-splatting/scene/gaussian_model.py
ENV PYTHONPATH=/workspace/SoMA
WORKDIR /workspace

# PyTorch3D is a separate dependency probe; SoMA's active model does not import it.
FROM runtime AS pytorch3d-probe
ENV FORCE_CUDA=1
COPY vendor/pytorch3d /opt/pytorch3d
RUN python3.10 -m pip install --no-cache-dir \
    'fvcore==0.1.5.post20221221' 'iopath==0.1.10' \
    && python3.10 -m pip install --no-build-isolation --no-deps /opt/pytorch3d

FROM runtime AS final
