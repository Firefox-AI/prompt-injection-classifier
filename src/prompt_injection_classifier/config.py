from typing import Literal

from pydantic import BaseModel, NonNegativeInt, PositiveInt
from pydantic_settings import BaseSettings


class ModelSpec(BaseModel):
    # Hugging Face repo id, or a local directory with the same layout.
    source: str
    # ONNX file inside `source`. External weights (`<onnx_file>_data`) are
    # picked up too, if the model has them.
    onnx_file: str = "onnx/model.onnx"
    # Hugging Face branch, tag or commit. Ignored for local directories.
    revision: str | None = None
    # Texts longer than one window are split into overlapping windows.
    # Window length, special tokens included. Unset: the model's max length.
    # Smaller windows are faster but change detection quality.
    window_tokens: PositiveInt | None = None
    # Tokens shared by neighbouring windows, so an injection shorter than that
    # is whole in at least one window.
    window_overlap: NonNegativeInt = 100


class Env(BaseSettings):
    # Model pool, request `model_name` alias -> model, as JSON. Set by the
    # deployment, e.g.
    # MODELS='{"guard-small": {"source": "Horizon-Labs/prompt-injection-guard-small"}}'
    # Every entry is downloaded and loaded at startup. Each model needs
    # tokenizer.json and the ONNX file. config.json (labels, multi-label) and
    # tokenizer_config.json (max length) are optional.
    MODELS: dict[str, ModelSpec] = {}
    # Upper bound on all texts of one request, so a huge request can't hold a
    # replica for minutes.
    MAX_REQUEST_TOKENS: PositiveInt = 131_072
    # Windows of one text are scored in batches of up to this many tokens.
    # Bounds GPU memory: attention memory grows with batch * length^2.
    BATCH_TOKENS: PositiveInt = 16_384
    # cuda: onnxruntime CUDA provider, the Ray actor asks for one GPU, startup
    # fails without one. cpu: local runs and tests.
    DEVICE: Literal["cuda", "cpu"] = "cuda"
    # onnxruntime CPU threads per model, also the Ray actor's num_cpus.
    INTRA_OP_THREADS: PositiveInt = 2


env = Env()
