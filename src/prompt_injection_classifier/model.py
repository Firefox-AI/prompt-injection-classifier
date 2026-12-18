"""ONNX text classifier: tokenizer.json + onnxruntime."""

import json
import os
import re
from bisect import bisect_left
from concurrent.futures import Future, ThreadPoolExecutor, wait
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
GPU_ERRORS = (
    "Failed to allocate memory",
    "CUDA out of memory",
    "CUDA failure",
    "CUBLAS",
    "CUDNN",
)
# TensorRT engines are built for a fixed range of shapes: up to this many
# tokens per window (the 1024-token windows the models are trained on) and
# TENSORRT_MAX_ROWS windows per batch.
TENSORRT_MAX_TOKENS = 1024
TENSORRT_MAX_ROWS = 8
# Characters that take two UTF-16 code units in a JS string.
ASTRAL = re.compile("[\U00010000-\U0010ffff]")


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
    # Most windows per batch, None for no limit.
    max_rows: int | None = None
    _full_session = None

    def __init__(self, spec: ModelSpec) -> None:
        from tokenizers import Tokenizer

        if spec.parallel_windows and not spec.tensorrt:
            raise ValueError("parallel_windows requires tensorrt")
        root = download(spec)

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        config = _read_json(root / "config.json")
        self.labels = {int(i): label for i, label in config.get("id2label", {}).items()}
        self.multi_label = config.get("problem_type") == "multi_label_classification"

        # Longest window the model takes, special tokens included. Tokenizers
        # with no limit declared get 512.
        max_tokens = int(
            _read_json(root / "tokenizer_config.json").get("model_max_length", 512)
        )
        self.max_tokens = 512 if max_tokens > 100_000 else max_tokens

        if spec.tensorrt:
            if env.DEVICE != "cuda":
                raise ValueError(f"tensorrt needs DEVICE=cuda for {spec.source}")
            self.max_tokens = min(self.max_tokens, TENSORRT_MAX_TOKENS)
            self.max_rows = TENSORRT_MAX_ROWS
        self.session = self._create_session(root, spec)
        self.input_names = {i.name for i in self.session.get_inputs()}
        # Special tokens around one sequence, e.g. [CLS] ... [SEP].
        plain = self.tokenizer.encode("a", add_special_tokens=False).ids
        full = self.tokenizer.encode("a").ids
        start = next(i for i in range(len(full)) if full[i : i + len(plain)] == plain)
        self.prefix, self.suffix = full[:start], full[start + len(plain) :]
        if spec.tensorrt:
            # The first run builds the engine, so do it before taking requests.
            self._score_batch([[0] * 8])
        if spec.parallel_windows:
            self._full_session = self._create_session(root, spec, fixed=True)
            self._score_parallel([[0] * self.max_tokens])

    def _window_dimensions(self) -> tuple[str, str]:
        inputs = self.session.get_inputs()
        shape = inputs[0].shape
        if any(i.shape != shape for i in inputs):
            raise ValueError("parallel_windows requires matching input shapes")
        match shape:
            case [str(batch), str(sequence)] if batch != sequence:
                return batch, sequence
        raise ValueError(
            "parallel_windows requires named batch and sequence dimensions"
        )

    def _create_session(self, root: Path, spec: ModelSpec, *, fixed: bool = False):
        import onnxruntime as ort

        options = ort.SessionOptions()  # ty: ignore [possibly-missing-attribute]
        options.intra_op_num_threads = env.INTRA_OP_THREADS
        options.inter_op_num_threads = 1
        provider = f"{env.DEVICE.upper()}ExecutionProvider"
        provider_options = {}
        if env.DEVICE == "cuda":
            ort.preload_dlls()
            provider_options["arena_extend_strategy"] = "kSameAsRequested"
        providers = [(provider, provider_options)]
        if fixed:
            batch, sequence = self._window_dimensions()
            options.add_free_dimension_override_by_name(batch, 1)
            options.add_free_dimension_override_by_name(sequence, self.max_tokens)
        if spec.tensorrt:
            provider = "TensorrtExecutionProvider"
            trt = self._tensorrt_options(root, spec, fixed=fixed)
            providers.insert(0, (provider, trt))
        session = ort.InferenceSession(
            str(root / spec.onnx_file), options, providers=providers
        )
        # Never silently fall back to CPU on startup or after a GPU failure.
        if provider not in session.get_providers():
            raise RuntimeError(f"{provider} is not available")
        session.disable_fallback()
        if fixed and any(i.shape != [1, self.max_tokens] for i in session.get_inputs()):
            raise ValueError("TensorRT full-window dimensions were not applied")
        return session

    def _tensorrt_options(self, root: Path, spec: ModelSpec, *, fixed: bool) -> dict:
        import importlib

        import onnxruntime as ort

        cache = root / (f"tensorrt-1x{self.max_tokens}" if fixed else "tensorrt")
        options = {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache),
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": str(cache),
        }
        if fixed:
            return options

        # The tensorrt-cu12-libs wheel loads libnvinfer on import, where
        # onnxruntime's TensorRT provider finds it.
        importlib.import_module("tensorrt_libs")
        # Every input needs a shape range, so read their names first.
        names = [
            i.name
            for i in ort.InferenceSession(
                str(root / spec.onnx_file), providers=["CPUExecutionProvider"]
            ).get_inputs()
        ]

        def shapes(rows: int, tokens: int) -> str:
            return ",".join(f"{n}:{rows}x{tokens}" for n in names)

        return options | {
            "trt_profile_min_shapes": shapes(1, 1),
            # Full windows, one per batch, are the common case.
            "trt_profile_opt_shapes": shapes(1, self.max_tokens),
            "trt_profile_max_shapes": shapes(TENSORRT_MAX_ROWS, self.max_tokens),
        }

    def window_body(self, window: int) -> int:
        """Text tokens in a window of `window` tokens, special tokens excluded."""
        return window - len(self.prefix) - len(self.suffix)

    def windows(
        self, text: str, overlap: int, window: int
    ) -> list[tuple[int, int, list[int]]]:
        """Split `text` into windows of up to `window` tokens, each sharing
        `overlap` tokens with the one before. Returns (start, end, ids) per
        window, with [start, end) in UTF-16 code units, as JS String.slice takes.
        """
        # encode_batch releases the GIL, encode holds it for the whole page.
        enc = self.tokenizer.encode_batch([text], add_special_tokens=False)[0]
        ids, offsets = enc.ids, enc.offsets
        # Offsets count code points. A JS string counts astral characters twice.
        astral = [m.start() for m in ASTRAL.finditer(text)]
        body = self.window_body(window)
        out = []
        first = 0
        while first < len(ids):
            last = min(first + body, len(ids))
            start, end = offsets[first][0], offsets[last - 1][1]
            out.append(
                (
                    start + bisect_left(astral, start),
                    end + bisect_left(astral, end),
                    self.prefix + ids[first:last] + self.suffix,
                )
            )
            if last == len(ids):
                break
            first = last - overlap
        return out

    def scores(self, seqs: list[list[int]]) -> list[dict[str, float]]:
        """Score every sequence, in input order. Each must fit `max_tokens`.

        Full windows can overlap the short final window. Other inputs run shortest first
        in batches of up to BATCH_TOKENS padded tokens.
        """
        if not seqs:
            return []
        if (
            self._full_session is not None
            and len(seqs) > 1
            and all(len(row) == self.max_tokens for row in seqs[:-1])
        ):
            return self._score_parallel(seqs)

        groups: list[list[int]] = [[]]
        for i in sorted(range(len(seqs)), key=lambda i: len(seqs[i])):
            # Sorted, so seqs[i] is the longest and sets the padded length.
            group = groups[-1]
            if group and (
                (len(group) + 1) * len(seqs[i]) > env.BATCH_TOKENS
                or len(group) == self.max_rows
            ):
                groups.append([])
            groups[-1].append(i)
        results: list[dict[str, float]] = [{}] * len(seqs)
        for group in groups:
            for i, s in zip(group, self._score_batch([seqs[i] for i in group])):
                results[i] = s
        return results

    def _score_parallel(self, seqs: list[list[int]]) -> list[dict[str, float]]:
        if len(seqs[-1]) == self.max_tokens:
            return _inference_threads.submit(self._run_full, seqs).result()

        # With one worker a failed tail should stop the page before the first full window.
        tail = self._submit_batch(seqs[-1:])
        full = _inference_threads.submit(self._run_full, seqs[:-1], tail)
        wait([full, tail])
        return full.result() + tail.result()

    def _run_full(
        self, rows: list[list[int]], tail: Future | None = None
    ) -> list[dict[str, float]]:
        feed = self._mask_inputs(np.ones((1, self.max_tokens), dtype=np.int64))
        scores = []
        for row in np.asarray(rows, dtype=np.int64):
            if tail is not None and tail.done() and tail.exception() is not None:
                break
            feed["input_ids"] = row[None]
            scores.extend(self._run(self._full_session, feed))
        return scores

    def _score_batch(self, batch: list[list[int]]) -> list[dict[str, float]]:
        """One forward pass over sequences padded to the longest one. Padding
        is masked out, so scores match one sequence at a time."""
        return self._submit_batch(batch).result()

    def _submit_batch(self, batch: list[list[int]]) -> Future[list[dict[str, float]]]:
        input_ids = np.zeros((len(batch), max(map(len, batch))), dtype=np.int64)
        attention_mask = np.zeros_like(input_ids)
        for row, ids in enumerate(batch):
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(ids)] = 1
        feed = self._mask_inputs(attention_mask)
        feed["input_ids"] = input_ids
        return _inference_threads.submit(self._run, self.session, feed)

    def _mask_inputs(self, mask: np.ndarray) -> dict[str, np.ndarray]:
        feed = {}
        if "attention_mask" in self.input_names:
            feed["attention_mask"] = mask
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(mask)
        return feed

    def _run(self, session, feed) -> list[dict[str, float]]:
        try:
            outputs = session.run(None, feed)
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
