# DeepStream pipeline image. Build:  docker build -t vehicle-pipeline .
ARG DS_IMAGE=nvcr.io/nvidia/deepstream:7.1-triton-multiarch
FROM ${DS_IMAGE}

# pyds = Python bindings for DeepStream metadata. The wheel version must match your
# DeepStream release (see https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases).
ARG PYDS_WHEEL=https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v1.2.0/pyds-1.2.0-cp310-cp310-linux_x86_64.whl

RUN /opt/nvidia/deepstream/deepstream/user_additional_install.sh \
 && apt-get update \
 && apt-get install -y --no-install-recommends python3-pip python3-gi python3-gst-1.0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements/pipeline.txt requirements/pipeline.txt
RUN pip3 install --no-cache-dir -r requirements/pipeline.txt "${PYDS_WHEEL}"

COPY . .
RUN chmod +x scripts/*.sh
CMD ["bash", "-c", "./scripts/setup_models.sh && python3 -m pipeline.main --config configs/app_config.yml"]
