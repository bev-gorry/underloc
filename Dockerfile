# UnderLoc (IROS 2025): GPU image that replaces the three pixi environments by one pinned Python environment.
#
# Build:  docker build -t underloc:demo .
# Run everything on St Helens 2011-2013 (the first time it downloads 3.2 GB of images and about 2.6 GB of weights):
#   mkdir -p out
#   docker run --init --rm --gpus all --shm-size=1g --user "$(id -u):$(id -g)" -v "$PWD/out:/data" underloc:demo
# Single stages, in this order (each can be repeated; downloads and results are kept in out/):
#   ... underloc:demo fetch                                  (-e DOWNLOAD_THREADS=32 for a slow connection)
#   ... underloc:demo groundtruth
#   ... underloc:demo vpr megaloc                            (also cricavpr, cosplace, mixvpr, netvlad)
#   ... underloc:demo rerank --stride 15 --chunk 0           (then --chunk 1, 2, 3; --stride 1 re-ranks all queries)
#   ... underloc:demo merge --stride 15
#   ... underloc:demo evaluate --stride 15
#   ... underloc:demo check --stride 15
# Other descriptor sizes (after fetch and groundtruth):
#   ... --entrypoint python underloc:demo docker/sizes.py mixvpr:ResNet50:512 cosplace:ResNet50:512
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.15.1 scikit-learn==1.6.1 scikit-image==0.25.2 \
    faiss-cpu==1.8.0.post1 pandas==2.2.3 matplotlib==3.10.0 seaborn==0.13.2 opencv-python-headless==4.11.0.86 \
    pyyaml==6.0.2 tqdm==4.67.1 requests==2.32.3 transforms3d==0.4.2 haversine==2.9.0 loguru==0.7.3 gdown==5.2.0 \
    einops==0.8.1 pyproj==3.7.1 psutil==7.0.0 timm==1.0.15 fast-pytorch-kmeans==0.2.2 kornia==0.8.0

COPY . /opt/underloc
# The baselines that "pixi run git-clone" would fetch, at fixed commits
RUN git clone --recurse-submodules https://github.com/bev-gorry/VPR-methods-evaluation /opt/underloc/Baselines/VPR-methods-evaluation \
 && git -C /opt/underloc/Baselines/VPR-methods-evaluation checkout --recurse-submodules 3880b6ba69b3b1dd5e379525ddc93498e9fc8c8f \
 && git clone https://github.com/cvg/LightGlue /opt/underloc/Baselines/LightGlue \
 && git -C /opt/underloc/Baselines/LightGlue checkout 746fac2c042e05d1865315b1413419f1c1e7ba55

# NetVLAD's weights are fetched with wget; MixVPR's go to ./trained_models, which must be writable
RUN apt-get update && apt-get install -y --no-install-recommends wget && rm -rf /var/lib/apt/lists/* \
 && ln -s /data/trained_models /opt/underloc/Baselines/VPR-methods-evaluation/trained_models

RUN useradd --create-home --uid 1000 demo && mkdir -p /data && chown demo /data
ENV DATA_DIR=/data TORCH_HOME=/data/torch HOME=/data/home MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/underloc
USER demo
ENTRYPOINT ["python", "/opt/underloc/docker/demo.py"]
CMD ["all"]
