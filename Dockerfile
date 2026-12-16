# ray-llm base: the llm-serve RayService head runs this image too, so it keeps
# vLLM, haproxy and the same Ray. Ray version must match llm-serve rayVersion.
FROM rayproject/ray-llm:2.55.1-py311-cu128

USER root

COPY --from=ghcr.io/astral-sh/uv:0.10.8 /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Only add what ray-llm lacks, with loose specs, so vLLM's pins stay as they are.
# onnxruntime-gpu without the [cuda,cudnn] extras: it loads the CUDA 12 and
# cuDNN 9 wheels torch already installed. <1.27: 1.27 is built for CUDA 13.
RUN uv pip install --system --no-cache \
      "onnxruntime-gpu>=1.22,<1.27" \
      "pydantic_settings>=2.10.1" \
      fastapi \
      google-cloud-storage \
      huggingface_hub \
      tokenizers
# TensorRT for models with "tensorrt": true. ~6 GB. 10.16 is what the L4 bench
# ran with onnxruntime-gpu 1.26.
RUN uv pip install --system --no-cache --extra-index-url https://pypi.nvidia.com \
      "tensorrt-cu12-libs==10.16.*"

# Models from MODELS download here at startup.
ENV HF_HOME=/opt/hf-cache
RUN mkdir -p "${HF_HOME}" && chown 1000:1000 "${HF_HOME}" && chmod a+rwX "${HF_HOME}"

USER ray

COPY --chown=1000:1000 src/prompt_injection_classifier ./prompt_injection_classifier

EXPOSE 8000 8265

CMD ["ray", "start", "--head", "--dashboard-host=0.0.0.0", "--block"]
