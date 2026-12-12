# syntax=docker/dockerfile:1

# Build stage: full toolchain and BLAS, then a static-ish release binary that
# does not assume the build machine's CPU (-DGRAD_NATIVE_ARCH=OFF).
FROM ubuntu:24.04 AS build

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config libopenblas-dev ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGRAD_NATIVE_ARCH=OFF \
        -DBUILD_TESTS=OFF \
 && cmake --build build -j"$(nproc)"

# Runtime stage: just the binary, OpenBLAS, curl (to fetch the tiktoken
# vocabularies on first use) and the entrypoint.
FROM ubuntu:24.04

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libopenblas0 libgomp1 ca-certificates curl bash \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=build /src/build/grad /app/build/grad
COPY tools /app/tools
COPY data/shakespeare.txt /app/data/shakespeare.txt
COPY docker/entrypoint.sh /usr/local/bin/grad-entrypoint.sh

RUN chmod +x /usr/local/bin/grad-entrypoint.sh \
 && mkdir -p /app/runs

ENV GRAD_OUT_DIR=/app/runs
ENV HOME=/tmp

ENTRYPOINT ["/usr/local/bin/grad-entrypoint.sh"]
