# GPU base like Spindle: CUDA runtime and the /usr/local/nvidia driver paths GKE mounts.
FROM rayproject/ray:2.55.1-py311-gpu

USER root

COPY --from=ghcr.io/astral-sh/uv:0.10.8 /uv /usr/local/bin/uv

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# onnxruntime-gpu with its CUDA 12 + cuDNN 9 wheels (the base has CUDA 12.1 and
# no cuDNN). <1.28: later releases need CUDA 13, Spindle runs CUDA 12 on these
# L4 nodes. No torch.
# Pin Ray to the chart's rayVersion and match the llm-serve head image.
# protobuf<7: Ray 2.55 calls FieldDescriptor.label, which protobuf 7 removed.
RUN uv pip install --system --no-cache \
      "ray[serve]==2.55.1" \
      "protobuf<7" \
      "fastapi==0.133.0" \
      "huggingface_hub>=1.0" \
      "onnxruntime-gpu[cuda,cudnn]>=1.22,<1.28" \
      "pydantic>=2.12,<3" \
      "pydantic_settings>=2.10.1" \
      "tokenizers>=0.22"

# Models from MODELS download here at startup.
ENV HF_HOME=/opt/hf-cache
RUN mkdir -p "${HF_HOME}" && chown 1000:1000 "${HF_HOME}" && chmod a+rwX "${HF_HOME}"

USER ray

COPY --chown=1000:1000 src/prompt_injection_classifier ./prompt_injection_classifier

EXPOSE 8000 8265

CMD ["ray", "start", "--head", "--dashboard-host=0.0.0.0", "--block"]
