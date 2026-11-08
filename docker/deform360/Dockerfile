FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
    numpy==1.26.4 opencv-contrib-python==4.10.0.84 \
    huggingface_hub==0.36.0 h5py==3.12.1 plyfile==1.1 \
    pytest==8.3.5

COPY . /opt/deform360
RUN python -m pip install --no-cache-dir --no-deps /opt/deform360
WORKDIR /workspace
