import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from ray import serve

from prompt_injection_classifier import model
from prompt_injection_classifier.config import ModelSpec, env
from prompt_injection_classifier.model import OnnxClassifier, activate, download_gcs
from prompt_injection_classifier.service import (
    MAX_CHARS_PER_TOKEN,
    ClassifierService,
    ClassifyRequest,
    app,
)


@pytest.fixture
def classifier():
    classifier = Mock(max_tokens=2048)
    classifier.window_body.side_effect = lambda window: window - 2
    classifier.windows.side_effect = lambda text, overlap, window: [
        (0, len(text), [1, 2, 3])
    ]
    classifier.scores.side_effect = lambda seqs: [
        {"SAFE": 0.03, "INJECTION": 0.97} for _ in seqs
    ]
    return classifier


@pytest.fixture
def service(classifier):
    service_class = ClassifierService.func_or_class.__bases__[0]
    service = object.__new__(service_class)
    service.classifiers = {"m": classifier}
    return service


def request(text="hi", model_name="m", **kw):
    return ClassifyRequest(model_name=model_name, text=text, **kw)


def test_classify_returns_scores_per_window(service, classifier):
    classifier.windows.side_effect = None
    classifier.windows.return_value = [(0, 5, [1]), (3, 9, [1, 2, 3])]
    response = service.classify(request("a b c d", overlap=2))

    scores = {"SAFE": 0.03, "INJECTION": 0.97}
    assert response.model_dump() == {
        "model_name": "m",
        "offset_unit": "utf-16",
        "windows": [
            {"start": 0, "end": 5, "tokens": 1, "scores": scores},
            {"start": 3, "end": 9, "tokens": 3, "scores": scores},
        ],
    }
    classifier.windows.assert_called_once_with("a b c d", 2, 1024)
    classifier.scores.assert_called_once_with([[1], [1, 2, 3]])


def test_classify_rejects_unknown_model_name(service, classifier):
    with pytest.raises(HTTPException) as exc:
        service.classify(request(model_name="nope"))

    assert exc.value.status_code == 400
    assert "Available: m" in exc.value.detail
    classifier.scores.assert_not_called()


def test_classify_rejects_overlap_of_a_whole_window(service, classifier):
    with pytest.raises(HTTPException) as exc:
        service.classify(request(overlap=1022))  # 1024 default window

    assert exc.value.status_code == 422
    classifier.windows.assert_not_called()


def test_classify_takes_window_up_to_model_max(service, classifier):
    service.classify(request(window=256, overlap=64))
    classifier.windows.assert_called_once_with("hi", 64, 256)

    classifier.max_tokens = 512
    service.classify(request())
    classifier.windows.assert_called_with("hi", 128, 512)

    for window, overlap in [(513, 0), (256, 254), (2, 0)]:
        with pytest.raises(HTTPException) as exc:
            service.classify(request(window=window, overlap=overlap))
        assert exc.value.status_code == 422


def test_classify_caps_total_tokens_before_any_inference(
    service, classifier, monkeypatch
):
    monkeypatch.setattr(env, "MAX_REQUEST_TOKENS", 3)
    classifier.windows.side_effect = lambda text, overlap, window: [(0, 1, [1, 2])] * 2

    with pytest.raises(HTTPException) as exc:  # each window fits, together not
        service.classify(request())

    assert exc.value.status_code == 413
    classifier.scores.assert_not_called()


def test_classify_rejects_huge_text_before_tokenizing(service, classifier, monkeypatch):
    monkeypatch.setattr(env, "MAX_REQUEST_TOKENS", 3)

    with pytest.raises(HTTPException) as exc:
        service.classify(request("x" * (3 * MAX_CHARS_PER_TOKEN + 1)))

    assert exc.value.status_code == 413
    classifier.windows.assert_not_called()


def test_classify_returns_503_on_oom_and_recovers(service, classifier):
    classifier.scores.side_effect = [MemoryError(), [{"SAFE": 0.99}]]
    req = request()

    with pytest.raises(HTTPException) as exc:
        service.classify(req)

    assert exc.value.status_code == 503
    assert service.classify(req).windows[0].scores["SAFE"] == 0.99


@pytest.mark.parametrize("status_code", [400, 500])
def test_classify_errors_do_not_log_input_text(
    service, classifier, caplog, monkeypatch, status_code
):
    canary = "private-inference-canary"
    failure = HTTPException(400, canary) if status_code == 400 else RuntimeError(canary)
    classifier.scores.side_effect = failure

    # Ray injects the replica instance for ingress routes. Exercise the same
    # app and middleware without starting a cluster or loading the model.
    monkeypatch.setattr(
        serve,
        "get_replica_context",
        lambda: SimpleNamespace(servable_object=service),
    )
    response = TestClient(app).post(
        "/classify",
        json={"model_name": "m", "text": canary},
    )

    assert response.status_code == status_code
    assert "Classifier request fail" in caplog.text
    assert canary not in caplog.text


def test_activate_matches_hf_pipeline_defaults():
    # softmax for single-label, sigmoid for multi-label and single-logit models
    assert activate(np.array([0.0, 0.0]), multi_label=False).tolist() == [0.5, 0.5]
    assert activate(np.array([0.0, 100.0]), multi_label=True).tolist() == [0.5, 1.0]
    assert activate(np.array([0.0]), multi_label=False).tolist() == [0.5]


def test_request_rejects_bad_body():
    with pytest.raises(ValidationError):
        request("")
    with pytest.raises(ValidationError):
        request(overlap=-1)
    with pytest.raises(ValidationError):
        request(window=0)


def word_classifier(max_tokens):
    """A real tokenizer: one token per word, wrapped in [CLS] ... [SEP]."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    words = ["[UNK]", "[CLS]", "[SEP]", "a", "b", "c", "d", "e", "😀"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, "[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    clf = object.__new__(OnnxClassifier)
    clf.tokenizer, clf.max_tokens, clf.prefix, clf.suffix = tok, max_tokens, [1], [2]
    return clf


def test_windows_overlap_and_slice_like_js():
    clf = word_classifier(max_tokens=5)  # 3 words per window
    text = "a 😀 b c d e"

    windows = clf.windows(text, overlap=1, window=5)

    # JS String.slice counts 😀 as two code units.
    def js_slice(start, end):
        return text.encode("utf-16-le")[2 * start : 2 * end].decode("utf-16-le")

    assert [js_slice(s, e) for s, e, _ in windows] == ["a 😀 b", "b c d", "d e"]
    assert [ids for _, _, ids in windows] == [
        [1, 3, 8, 4, 2],
        [1, 4, 5, 6, 2],
        [1, 6, 7, 2],
    ]
    assert clf.windows(text, overlap=0, window=5)[1][2] == [1, 5, 6, 7, 2]
    assert clf.windows("   ", overlap=0, window=5) == []
    assert clf.scores([]) == []
    assert [ids for _, _, ids in clf.windows("a b c", overlap=0, window=3)] == [
        [1, 3, 2],
        [1, 4, 2],
        [1, 5, 2],
    ]


def test_scores_batches_shortest_first_and_keeps_input_order(monkeypatch):
    monkeypatch.setattr(env, "BATCH_TOKENS", 6)
    clf = object.__new__(OnnxClassifier)
    seen = []

    def score_batch(batch):
        seen.append(batch)
        return [{"len": len(ids)} for ids in batch]

    clf._score_batch = score_batch
    seqs = [[1] * 3, [1], [1] * 8, [1] * 6, [1] * 2, [1]]

    out = clf.scores(seqs)

    assert out == [{"len": len(s)} for s in seqs]
    # Sorted lengths 1,1,2,3,6. Rows * longest must stay <= 6: adding the 3
    # to [1,1,2] gives 4*3, so it starts a new batch, and 2*6 does too. The 8
    # is over the limit on its own, so it runs alone.
    assert [[len(ids) for ids in b] for b in seen] == [[1, 1, 2], [3], [6], [8]]


def test_parallel_windows_requires_tensorrt():
    with pytest.raises(ValueError, match="requires tensorrt"):
        OnnxClassifier(ModelSpec(source="local", parallel_windows=True))


@pytest.mark.parametrize("fixed_shape", [[1, 1024], [1, "tokens"]])
def test_parallel_windows_startup(tmp_path, monkeypatch, fixed_shape):
    import onnxruntime as ort

    word_classifier(5).tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"model_max_length": 1024}')
    monkeypatch.setattr(env, "DEVICE", "cuda")
    monkeypatch.setattr(ort, "preload_dlls", Mock())
    monkeypatch.setattr(OnnxClassifier, "_tensorrt_options", Mock(return_value={}))
    options = [Mock(), Mock()]
    monkeypatch.setattr(ort, "SessionOptions", Mock(side_effect=options))
    dynamic, fixed = Mock(), Mock()
    for session, shape in [(dynamic, ["batch", "tokens"]), (fixed, fixed_shape)]:
        session.get_inputs.return_value = [
            SimpleNamespace(name="input_ids", shape=shape)
        ]
        session.get_providers.return_value = ["TensorrtExecutionProvider"]
        session.run.return_value = [np.array([[0, 1]])]
    monkeypatch.setattr(ort, "InferenceSession", Mock(side_effect=[dynamic, fixed]))

    spec = ModelSpec(source=str(tmp_path), tensorrt=True, parallel_windows=True)
    if fixed_shape != [1, 1024]:
        with pytest.raises(ValueError, match="dimensions were not applied"):
            OnnxClassifier(spec)
        fixed.run.assert_not_called()
        return

    OnnxClassifier(spec)
    options[0].add_free_dimension_override_by_name.assert_not_called()
    assert options[1].add_free_dimension_override_by_name.call_args_list == [
        call("batch", 1),
        call("tokens", 1024),
    ]
    assert dynamic.run.call_args.args[1]["input_ids"].shape == (1, 8)
    assert fixed.run.call_args.args[1]["input_ids"].shape == (1, 1024)


@pytest.fixture
def parallel():
    clf = word_classifier(5)
    clf.labels, clf.multi_label = {0: "SAFE", 1: "INJECTION"}, False
    clf.input_names = {"input_ids", "attention_mask", "token_type_ids"}
    clf.session = Mock()
    clf._full_session = Mock()
    return clf


def test_full_windows_overlap_tail_and_keep_order(parallel, monkeypatch):
    overlap = threading.Barrier(2, timeout=2)

    def full(_, feed):
        if feed["input_ids"][0, 0] == 1:
            overlap.wait()
        assert feed["input_ids"].shape == (1, 5)
        assert feed["attention_mask"].all() and not feed["token_type_ids"].any()
        return [np.array([[0, feed["input_ids"][0, 0]]])]

    def tail(_, feed):
        overlap.wait()
        assert feed["input_ids"].tolist() == [[3, 3]]
        return [np.array([[0, 3]])]

    parallel._full_session.run.side_effect = full
    parallel.session.run.side_effect = tail
    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setattr(model, "_inference_threads", pool)
        scores = parallel.scores([[1] * 5, [2] * 5, [3, 3]])
    assert [s["INJECTION"] for s in scores] == pytest.approx(
        [activate(np.array([0, i]), False)[1] for i in (1, 2, 3)]
    )
    parallel.session.run.assert_called_once()


def test_only_full_windows_skip_dynamic_session(parallel):
    parallel._full_session.run.return_value = [np.array([[0, 1]])]
    assert len(parallel.scores([[1] * 5, [2] * 5])) == 2
    parallel.session.run.assert_not_called()


def test_short_windows_use_original_batching(parallel, monkeypatch):
    monkeypatch.setattr(env, "BATCH_TOKENS", 6)
    parallel._score_batch = Mock(return_value=[{"SAFE": 1.0}, {"SAFE": 0.5}])
    assert parallel.scores([[1, 2, 3], [4, 5]]) == [{"SAFE": 0.5}, {"SAFE": 1.0}]
    parallel._full_session.run.assert_not_called()
    parallel._score_batch.assert_called_once_with([[4, 5], [1, 2, 3]])


def test_tail_oom_skips_remaining_full_windows(parallel, monkeypatch):
    parallel.session.run.side_effect = RuntimeError("CUDA out of memory")
    with ThreadPoolExecutor(1) as pool:
        monkeypatch.setattr(model, "_inference_threads", pool)
        with pytest.raises(MemoryError):
            parallel.scores([[1] * 5] * 127 + [[2, 3]])
    parallel._full_session.run.assert_not_called()


def test_tail_failure_during_first_full_window(parallel):
    tail = Future()
    parallel._submit_batch = Mock(return_value=tail)

    def run_first_window(_, feed):
        tail.set_exception(MemoryError())
        return [np.array([[0, 1]])]

    parallel._full_session.run.side_effect = run_first_window
    with pytest.raises(MemoryError):
        parallel.scores([[1] * 5, [2] * 5, [3, 3]])
    parallel._full_session.run.assert_called_once()


def test_full_window_oom_reaches_service(service, parallel):
    parallel._full_session.run.side_effect = RuntimeError("CUDA out of memory")
    service.classifiers["m"] = parallel
    with pytest.raises(HTTPException) as exc:
        service.classify(request("a b c d e", overlap=1))
    assert exc.value.status_code == 503


def test_scores_caps_rows_per_batch(monkeypatch):
    monkeypatch.setattr(env, "BATCH_TOKENS", 100)
    clf = object.__new__(OnnxClassifier)
    clf.max_rows = 2
    seen = []
    clf._score_batch = lambda batch: seen.append(batch) or [{} for _ in batch]

    clf.scores([[1]] * 5)

    assert [len(b) for b in seen] == [2, 2, 1]


def test_score_batch_pads_and_masks():
    clf = object.__new__(OnnxClassifier)
    clf.labels, clf.multi_label = {0: "SAFE", 1: "INJECTION"}, False
    clf.input_names = {"input_ids", "attention_mask"}
    fed = {}

    def run(_, inputs):
        fed.update(inputs, thread=threading.current_thread().name)
        return [np.array([[0.0, 0.0], [0.0, np.log(3)]])]

    clf.session = Mock(run=run)

    out = clf._score_batch([[5, 6, 7], [8]])

    assert fed["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert fed["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    # Runs on the shared inference threads, never on the caller's thread.
    assert fed.pop("thread") != threading.current_thread().name
    assert set(fed) == {"input_ids", "attention_mask"}
    assert out == [
        pytest.approx({"SAFE": 0.5, "INJECTION": 0.5}),
        pytest.approx({"SAFE": 0.25, "INJECTION": 0.75}),
    ]


def test_score_batch_turns_onnxruntime_oom_into_memory_error():
    clf = object.__new__(OnnxClassifier)
    clf.input_names = {"input_ids"}
    oom = "[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Failed to allocate memory"
    clf.session = Mock(run=Mock(side_effect=Exception(oom)))

    with pytest.raises(MemoryError):
        clf._score_batch([[1, 2]])

    clf.session.run.side_effect = Exception(
        "CUDA failure 3: cublasCreate(&cublas_handle_)"
    )
    with pytest.raises(MemoryError):
        clf._score_batch([[1, 2]])

    clf.session.run.side_effect = Exception("other")
    with pytest.raises(Exception, match="other"):
        clf._score_batch([[1, 2]])


def test_download_gcs_fetches_present_files_once(tmp_path, monkeypatch):
    from google.cloud import storage

    stored = {"models/m/v1/tokenizer.json": b"tok", "models/m/v1/onnx/model.onnx": b"x"}
    fetched = []

    class Blob:
        def __init__(self, name):
            self.name = name

        def exists(self):
            return self.name in stored

        def download_to_filename(self, path):
            fetched.append(self.name)
            Path(path).write_bytes(stored[self.name])

    client = Mock()
    client.bucket.return_value.blob.side_effect = Blob
    monkeypatch.setattr(storage, "Client", lambda: client)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    files = ["tokenizer.json", "config.json", "onnx/model.onnx"]

    root = download_gcs("gs://bucket/models/m/v1/", files)
    download_gcs("gs://bucket/models/m/v1/", files)

    client.bucket.assert_called_with("bucket")
    assert root == tmp_path / "gcs" / "bucket" / "models/m/v1"
    assert (root / "onnx/model.onnx").read_bytes() == b"x"
    assert not (root / "config.json").exists()
    assert sorted(fetched) == sorted(stored)  # second call downloads nothing
    assert not list(root.rglob("*.partial"))
