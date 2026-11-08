FROM deformable-empm:pipeline-cu128

ENV CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 \
    PYGLET_HEADLESS=1 QT_QPA_PLATFORM=offscreen PYTHONNOUSERSITE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglu1-mesa libegl1 libgles2 libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*
COPY PhysTwin/gaussian_splatting/submodules/diff-gaussian-rasterization /opt/phystwin-rasterizer
COPY PhysTwin/gaussian_splatting/submodules/simple-knn /opt/phystwin-simple-knn
# The upstream RTX 5090 instructions require cstdint with CUDA 12.8.
RUN sed -i '1i #include <cstdint>' /opt/phystwin-rasterizer/cuda_rasterizer/rasterizer_impl.h \
    && python3.10 -m pip install --no-build-isolation --force-reinstall /opt/phystwin-rasterizer \
    && python3.10 -m pip install --no-build-isolation --force-reinstall /opt/phystwin-simple-knn
WORKDIR /workspace/PhysTwin
