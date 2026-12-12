# RIAYN Task 1 image for the same-machine comparison (same base OS as the winner's runtime image).
#   docker build -f docker/riayn.Dockerfile -t riayn:task1 .
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake python3 python3-pip python3-dev libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir numpy h5py pyyaml pandas psutil matplotlib scipy tqdm
WORKDIR /app
COPY pyproject.toml README.md /app/
COPY cpp /app/cpp
COPY src /app/src
COPY scripts /app/scripts
COPY configs /app/configs
RUN rm -rf /app/cpp/build && cmake -S /app/cpp -B /app/cpp/build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /app/cpp/build -j"$(nproc)"
ENV PYTHONPATH=/app/src
