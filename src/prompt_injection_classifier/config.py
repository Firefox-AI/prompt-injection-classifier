from typing import Literal

from pydantic import BaseModel, PositiveInt
from pydantic_settings import BaseSettings


class ModelSpec(BaseModel):
    # Hugging Face repo id, gs://bucket/prefix, or a local directory, all with
    # the same layout.
    source: str
    # ONNX file inside `source`. External weights (`<onnx_file>_data`) are
    # picked up too, if the model has them.
    onnx_file: str = "onnx/model.onnx"
    # Hugging Face branch, tag or commit. Ignored for GCS and local directories.
    revision: str | None = None
    # Run on TensorRT in fp16 (cuda only), ~1.9x the CUDA provider on L4. The
    # engine builds at startup, ~1 min, and windows are capped at 1024 tokens.
    tensorrt: bool = False
    # Run full windows in a second TensorRT session alongside the short final window.
    parallel_windows: bool = False


class Env(BaseSettings):
    # Model pool, request `model_name` alias -> model, as JSON. Set by the
    # deployment, e.g.
    # MODELS='{"guard-small": {"source": "Horizon-Labs/prompt-injection-guard-small"}}'
    # Every entry is downloaded and loaded at startup. Each model needs
    # tokenizer.json and the ONNX file. config.json (labels, multi-label) and
    # tokenizer_config.json (max length) are optional.
    MODELS: dict[str, ModelSpec] = {}
    # Upper bound on all windows of one request, so a huge request can't hold a
    # replica for minutes.
    MAX_REQUEST_TOKENS: PositiveInt = 131_072
    # Windows of one request are scored in batches of up to this many padded
    # tokens. Bounds GPU memory: attention memory grows with batch * length^2.
    # A longer window runs alone.
    BATCH_TOKENS: PositiveInt = 16_384
    # cuda: onnxruntime CUDA provider, the Ray actor asks for one GPU, startup
    # fails without one. cpu: local runs and tests.
    DEVICE: Literal["cuda", "cpu"] = "cuda"
    # onnxruntime CPU threads per model, also the Ray actor's num_cpus.
    INTRA_OP_THREADS: PositiveInt = 2
    # Threads that run inference, shared by all models. Caps concurrent GPU
    # calls and the per-thread CUDA state onnxruntime keeps.
    INFERENCE_THREADS: PositiveInt = 4


env = Env()
