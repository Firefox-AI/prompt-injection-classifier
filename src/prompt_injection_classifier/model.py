"""ONNX text classifier: tokenizer.json + onnxruntime."""

import json
from pathlib import Path

import numpy as np

from prompt_injection_classifier.config import ModelSpec, env


def download(spec: ModelSpec) -> Path:
    """Return the model directory, downloading from Hugging Face if needed."""
    if Path(spec.source).is_dir():
        return Path(spec.source)

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            spec.source,
            revision=spec.revision,
            allow_patterns=[
                "tokenizer.json",
                "tokenizer_config.json",
                "config.json",
                spec.onnx_file,
                f"{spec.onnx_file}_data",
            ],
        )
    )


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


class OnnxClassifier:
    def __init__(self, spec: ModelSpec) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = download(spec)

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        config = _read_json(root / "config.json")
        self.labels = {int(i): label for i, label in config.get("id2label", {}).items()}
        self.multi_label = config.get("problem_type") == "multi_label_classification"

        # Special tokens around every window ([CLS] ... [SEP], <s> ... </s>).
        self.prefix, self.suffix = special_tokens(self.tokenizer)
        # Content tokens per window: the model's max length minus its special
        # tokens. Tokenizers with no limit declared get 512.
        model_max = int(
            _read_json(root / "tokenizer_config.json").get("model_max_length", 512)
        )
        if model_max > 100_000:
            model_max = 512
        model_max = min(model_max, spec.window_tokens or model_max)
        if model_max > env.BATCH_TOKENS:
            raise ValueError(
                f"BATCH_TOKENS must be at least {model_max} for {spec.source}"
            )
        self.window = model_max - len(self.prefix) - len(self.suffix)
        self.overlap = spec.window_overlap
        if self.overlap >= self.window:
            raise ValueError(
                f"window_overlap must be below {self.window} for {spec.source}"
            )

        provider = f"{env.DEVICE.upper()}ExecutionProvider"
        if env.DEVICE == "cuda":
            # CUDA and cuDNN come from the onnxruntime-gpu[cuda,cudnn] wheels.
            ort.preload_dlls()
        options = ort.SessionOptions()  # ty: ignore [possibly-missing-attribute]
        options.intra_op_num_threads = env.INTRA_OP_THREADS
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(root / spec.onnx_file), options, providers=[provider]
        )
        # onnxruntime falls back to CPU silently when CUDA is missing. Fail
        # instead: a GPU deployment running on CPU is ~50x slower.
        if provider not in self.session.get_providers():
            raise RuntimeError(f"{provider} is not available")
        # onnxruntime also retries on CPU after a provider failure at run time
        # and stays there. Raise instead.
        self.session.disable_fallback()
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, text: str) -> list[int]:
        """Content token ids, without special tokens."""
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def scores(self, ids: list[int]) -> tuple[dict[str, float], int]:
        """Score content ids window by window.

        Returns each label's highest score across windows, and the window count.
        For an attack label that is "the most suspicious window".
        """
        batch = [
            self.prefix + w + self.suffix
            for w in windows(ids, self.window, self.overlap)
        ]
        size = env.BATCH_TOKENS // len(batch[0])
        per_window = [
            s
            for i in range(0, len(batch), size)
            for s in self._score_batch(batch[i : i + size])
        ]
        return {
            label: max(s[label] for s in per_window) for label in per_window[0]
        }, len(per_window)

    def _score_batch(self, batch: list[list[int]]) -> list[dict[str, float]]:
        """One forward pass over windows padded to the longest one. Padding is
        masked out, so scores match one window at a time."""
        input_ids = np.zeros((len(batch), max(map(len, batch))), dtype=np.int64)
        attention_mask = np.zeros_like(input_ids)
        for row, ids in enumerate(batch):
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(ids)] = 1
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": np.zeros_like(input_ids),
        }
        try:
            outputs = self.session.run(
                None, {k: v for k, v in inputs.items() if k in self.input_names}
            )
        except Exception as exc:
            # onnxruntime reports allocation failures as a generic RuntimeException.
            if "Failed to allocate memory" in str(exc):
                raise MemoryError from None
            raise
        return [
            {
                self.labels.get(i, f"LABEL_{i}"): float(p)
                for i, p in enumerate(activate(logits, self.multi_label))
            }
            for logits in np.asarray(outputs[0], dtype=np.float64)
        ]


def windows(ids: list[int], size: int, overlap: int) -> list[list[int]]:
    """Windows of `size` tokens, neighbours sharing `overlap`. Always at least
    one window."""
    starts = range(0, max(len(ids) - overlap, 1), size - overlap)
    return [ids[i : i + size] for i in starts]


def special_tokens(tokenizer) -> tuple[list[int], list[int]]:
    """Ids the tokenizer adds before and after a single text."""
    probe = tokenizer.encode("a", add_special_tokens=False).ids
    full = tokenizer.encode("a").ids
    for i in range(len(full) - len(probe) + 1):
        if full[i : i + len(probe)] == probe:
            return full[:i], full[i + len(probe) :]
    raise ValueError("cannot locate special tokens in the tokenizer output")


def activate(logits: np.ndarray, multi_label: bool) -> np.ndarray:
    """Same as the Hugging Face text-classification pipeline: sigmoid per label for
    multi-label and single-logit models, softmax across labels otherwise. No
    calibration on top."""
    if multi_label or len(logits) == 1:
        return 1 / (1 + np.exp(-logits))
    probs = np.exp(logits - logits.max())
    return probs / probs.sum()
