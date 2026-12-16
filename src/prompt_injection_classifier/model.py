"""ONNX text classifier: tokenizer.json + onnxruntime."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from prompt_injection_classifier.config import ModelSpec, env

# Every session.run goes through these threads. onnxruntime's CUDA provider
# keeps cuBLAS/cuDNN handles and workspace per calling thread and never frees
# them, so running on Serve's request threads (up to ~40) fills the GPU, and
# then every new thread fails in cublasCreate until the replica restarts.
_inference_threads = ThreadPoolExecutor(env.INFERENCE_THREADS)
# onnxruntime errors that mean the GPU is out of memory or broken, not that the
# input is bad.
GPU_ERRORS = ("Failed to allocate memory", "CUDA failure", "CUBLAS", "CUDNN")


def download(spec: ModelSpec) -> Path:
    """Return the model directory, downloading from GCS or Hugging Face if needed."""
    files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        spec.onnx_file,
        f"{spec.onnx_file}_data",
    ]
    if spec.source.startswith("gs://"):
        return download_gcs(spec.source, files)
    if Path(spec.source).is_dir():
        return Path(spec.source)

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(spec.source, revision=spec.revision, allow_patterns=files)
    )


def download_gcs(uri: str, files: list[str]) -> Path:
    """Download `files` under gs://bucket/prefix into the cache, skipping
    the ones the prefix doesn't have. Auth: Application Default Credentials."""
    from google.cloud import storage

    bucket_name, _, prefix = uri.removeprefix("gs://").partition("/")
    prefix = prefix.strip("/")
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = cache / "gcs" / bucket_name / prefix
    bucket = storage.Client().bucket(bucket_name)
    for name in files:
        target = root / name
        blob = bucket.blob(f"{prefix}/{name}" if prefix else name)
        if target.is_file() or not blob.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        # Rename at the end, so a crash mid-download never leaves a file
        # that a restarted replica would take as complete.
        partial = target.with_name(f"{target.name}.partial")
        blob.download_to_filename(str(partial))
        partial.rename(target)
    return root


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

        # Longest chunk the model takes, special tokens included. Tokenizers
        # with no limit declared get 512.
        max_tokens = int(
            _read_json(root / "tokenizer_config.json").get("model_max_length", 512)
        )
        self.max_tokens = 512 if max_tokens > 100_000 else max_tokens
        if self.max_tokens > env.BATCH_TOKENS:
            raise ValueError(
                f"BATCH_TOKENS must be at least {self.max_tokens} for {spec.source}"
            )

        provider = f"{env.DEVICE.upper()}ExecutionProvider"
        if env.DEVICE == "cuda":
            # CUDA and cuDNN come from the onnxruntime-gpu[cuda,cudnn] wheels.
            ort.preload_dlls()
        options = ort.SessionOptions()  # ty: ignore [possibly-missing-attribute]
        options.intra_op_num_threads = env.INTRA_OP_THREADS
        options.inter_op_num_threads = 1
        # The arena grows by what a run asks for, not to the next power of two.
        provider_options = (
            {"arena_extend_strategy": "kSameAsRequested"}
            if env.DEVICE == "cuda"
            else {}
        )
        self.session = ort.InferenceSession(
            str(root / spec.onnx_file),
            options,
            providers=[(provider, provider_options)],
        )
        # onnxruntime falls back to CPU silently when CUDA is missing. Fail
        # instead: a GPU deployment running on CPU is ~50x slower.
        if provider not in self.session.get_providers():
            raise RuntimeError(f"{provider} is not available")
        # onnxruntime also retries on CPU after a provider failure at run time
        # and stays there. Raise instead.
        self.session.disable_fallback()
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Token ids per text, special tokens included."""
        return [e.ids for e in self.tokenizer.encode_batch(texts)]

    def scores(self, seqs: list[list[int]]) -> list[dict[str, float]]:
        """Score every sequence, in input order. Each must fit `max_tokens`.

        Sequences run shortest first, in batches of up to BATCH_TOKENS padded
        tokens, so similar lengths share a batch and padding stays small.
        """
        groups: list[list[int]] = [[]]
        for i in sorted(range(len(seqs)), key=lambda i: len(seqs[i])):
            # Sorted, so seqs[i] is the longest and sets the padded length.
            if groups[-1] and (len(groups[-1]) + 1) * len(seqs[i]) > env.BATCH_TOKENS:
                groups.append([])
            groups[-1].append(i)
        results: list[dict[str, float]] = [{}] * len(seqs)
        for group in groups:
            for i, s in zip(group, self._score_batch([seqs[i] for i in group])):
                results[i] = s
        return results

    def _score_batch(self, batch: list[list[int]]) -> list[dict[str, float]]:
        """One forward pass over sequences padded to the longest one. Padding
        is masked out, so scores match one sequence at a time."""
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
        feed = {k: v for k, v in inputs.items() if k in self.input_names}
        try:
            outputs = _inference_threads.submit(self.session.run, None, feed).result()
        except Exception as exc:
            # onnxruntime reports GPU failures as generic exceptions.
            if any(e in str(exc) for e in GPU_ERRORS):
                raise MemoryError from None
            raise
        return [
            {
                self.labels.get(i, f"LABEL_{i}"): float(p)
                for i, p in enumerate(activate(logits, self.multi_label))
            }
            for logits in np.asarray(outputs[0], dtype=np.float64)
        ]


def activate(logits: np.ndarray, multi_label: bool) -> np.ndarray:
    """Same as the Hugging Face text-classification pipeline: sigmoid per label for
    multi-label and single-logit models, softmax across labels otherwise. No
    calibration on top."""
    if multi_label or len(logits) == 1:
        return 1 / (1 + np.exp(-logits))
    probs = np.exp(logits - logits.max())
    return probs / probs.sum()
