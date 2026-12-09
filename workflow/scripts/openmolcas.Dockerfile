FROM ubuntu:24.04
LABEL org.opencontainers.image.source="https://gitlab.com/Molcas/OpenMolcas"
LABEL org.opencontainers.image.revision="32a60dfd712fb951e66e775fd4a515b5b65a5ac3"
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates git cmake make gcc g++ gfortran python3 python3-pyparsing python3-h5py \
    libopenblas64-0-openmp libhdf5-dev && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch v26.10 https://gitlab.com/Molcas/OpenMolcas.git /opt/openmolcas-src \
    && test "$(git -C /opt/openmolcas-src rev-parse HEAD)" = 32a60dfd712fb951e66e775fd4a515b5b65a5ac3
COPY mn-libwignernj-0.6.0.tar.gz /tmp/
# Official v0.6.0, commit 0c907ee4e726343e333be1d4c8663172da95cbe8.
# Transfer the verified source archive when the build host cannot reach GitHub.
RUN echo '55ff16c168168a3b0b666baf49555e2e474f52e62a01f95ef69766475e5c2e9c  /tmp/mn-libwignernj-0.6.0.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/mn-libwignernj-0.6.0.tar.gz -C /opt \
    && cmake -S /opt/libwignernj -B /opt/libwignernj-build -DCMAKE_BUILD_TYPE=Release \
       -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    && cmake --build /opt/libwignernj-build --parallel 16 \
    && cmake --install /opt/libwignernj-build
RUN cmake -S /opt/openmolcas-src -B /opt/openmolcas-build \
    -DCMAKE_INSTALL_PREFIX=/opt/openmolcas -DLINALG=Manual \
    -DLINALG_LIBRARIES=/usr/lib/x86_64-linux-gnu/libopenblas64.so.0 \
    -DOPENMP=ON -DHDF5=ON -DTOOLS=ON -DBUILD_SHARED_LIBS=ON \
    && cmake --build /opt/openmolcas-build --parallel 16 \
    && cmake --install /opt/openmolcas-build
ENV MOLCAS=/opt/openmolcas MOLCAS_MEM=24000 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-lxml \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
ENTRYPOINT ["/opt/openmolcas/pymolcas"]
