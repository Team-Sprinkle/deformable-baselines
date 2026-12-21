FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        blender \
        ca-certificates \
        ffmpeg \
        libegl1 \
        python3 \
        python3-numpy \
        python3-pil \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

ENTRYPOINT ["python3", "scripts/synthetic_data/build_dataset.py", "--blender", "/usr/bin/blender", "--ffmpeg", "/usr/bin/ffmpeg"]
