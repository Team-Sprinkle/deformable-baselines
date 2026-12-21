FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends blender ca-certificates libegl1 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

ENTRYPOINT ["python3", "scripts/static_data/build_dataset.py", "--blender", "/usr/bin/blender"]
