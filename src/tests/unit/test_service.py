from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from ray import serve

from prompt_injection_classifier.config import env
from prompt_injection_classifier.model import (
    OnnxClassifier,
    activate,
    special_tokens,
    windows,
)
from prompt_injection_classifier.service import (
    MAX_BATCH,
    MAX_CHARS_PER_TOKEN,
    ClassifierService,
    ClassifyRequest,
    app,
)


@pytest.fixture
def classifier():
    classifier = Mock()
    classifier.encode.return_value = [1, 2, 3]
    classifier.scores.return_value = ({"SAFE": 0.03, "INJECTION": 0.97}, 1)
    return classifier


@pytest.fixture
def service(classifier):
    service_class = ClassifierService.func_or_class.__bases__[0]
    service = object.__new__(service_class)
    service.classifiers = {"m": classifier}
    return service


def test_classify_returns_scores_per_text(service, classifier):
    classifier.encode.side_effect = [[1], [1, 2, 3]]
    response = service.classify(ClassifyRequest(model_name="m", texts=["a", "b c"]))

    assert response.model_dump() == {
        "model_name": "m",
        "results": [
            {"scores": {"SAFE": 0.03, "INJECTION": 0.97}, "tokens": 1, "windows": 1},
            {"scores": {"SAFE": 0.03, "INJECTION": 0.97}, "tokens": 3, "windows": 1},
        ],
    }


def test_classify_rejects_unknown_model_name(service, classifier):
    with pytest.raises(HTTPException) as exc:
        service.classify(ClassifyRequest(model_name="nope", texts=["hi"]))

    assert exc.value.status_code == 400
    assert "Available: m" in exc.value.detail
    classifier.scores.assert_not_called()


def test_classify_caps_total_tokens_before_any_inference(
    service, classifier, monkeypatch
):
    monkeypatch.setattr(env, "MAX_REQUEST_TOKENS", 3)
    classifier.encode.side_effect = [[1, 2], [3, 4]]  # each fits, together not

    with pytest.raises(HTTPException) as exc:
        service.classify(ClassifyRequest(model_name="m", texts=["ab", "cd"]))

    assert exc.value.status_code == 413
    classifier.scores.assert_not_called()


def test_classify_rejects_huge_text_before_tokenizing(service, classifier, monkeypatch):
    monkeypatch.setattr(env, "MAX_REQUEST_TOKENS", 3)
    text = "x" * (3 * MAX_CHARS_PER_TOKEN + 1)

    with pytest.raises(HTTPException) as exc:
        service.classify(ClassifyRequest(model_name="m", texts=[text]))

    assert exc.value.status_code == 413
    classifier.encode.assert_not_called()


def test_classify_returns_503_on_oom_and_recovers(service, classifier):
    classifier.scores.side_effect = [
        MemoryError(),
        ({"SAFE": 0.99, "INJECTION": 0.01}, 1),
    ]
    request = ClassifyRequest(model_name="m", texts=["text"])

    with pytest.raises(HTTPException) as exc:
        service.classify(request)

    assert exc.value.status_code == 503
    assert service.classify(request).results[0].scores["SAFE"] == 0.99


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
        "/classify", json={"model_name": "m", "texts": [canary]}
    )

    assert response.status_code == status_code
    assert "Classifier request fail" in caplog.text
    assert canary not in caplog.text


def test_activate_matches_hf_pipeline_defaults():
    # softmax for single-label, sigmoid for multi-label and single-logit models
    assert activate(np.array([0.0, 0.0]), multi_label=False).tolist() == [0.5, 0.5]
    assert activate(np.array([0.0, 100.0]), multi_label=True).tolist() == [0.5, 1.0]
    assert activate(np.array([0.0]), multi_label=False).tolist() == [0.5]


def test_request_rejects_empty_and_oversized_batches():
    with pytest.raises(ValidationError):
        ClassifyRequest(model_name="m", texts=[])
    with pytest.raises(ValidationError):
        ClassifyRequest(model_name="m", texts=[""])
    with pytest.raises(ValidationError):
        ClassifyRequest(model_name="m", texts=["x"] * (MAX_BATCH + 1))


@pytest.mark.parametrize("n", [0, 1, 99, 100, 101, 8190, 8191, 20_000])
def test_windows_match_reference_starts(n):
    ids = list(range(n))
    size, overlap = 8190, 100

    got = windows(ids, size, overlap)

    starts = range(0, max(n - overlap, 1), size - overlap)
    assert got == [ids[i : i + size] for i in starts]
    assert all(len(w) <= size for w in got)
    assert sorted({t for w in got for t in w}) == ids


def test_windows_keep_any_span_up_to_overlap_whole():
    ids, size, overlap = list(range(50)), 10, 4
    got = windows(ids, size, overlap)

    for start in range(len(ids) - overlap + 1):
        span = ids[start : start + overlap]
        assert any(span[0] in w and span[-1] in w for w in got), span


def test_special_tokens_finds_prefix_and_suffix():
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, add_special_tokens=True: (
        SimpleNamespace(ids=[0, 7, 2] if add_special_tokens else [7])
    )

    assert special_tokens(tokenizer) == ([0], [2])


def test_scores_wraps_each_window_and_takes_max_per_label(monkeypatch):
    monkeypatch.setattr(env, "BATCH_TOKENS", 5)  # one 5-token window per batch
    clf = object.__new__(OnnxClassifier)
    clf.prefix, clf.suffix, clf.window, clf.overlap = [0], [2], 3, 1
    seen = []

    def score_batch(batch):
        seen.append(batch)
        return [
            {"SAFE": 1 - (p := 0.9 if 30 in ids else 0.1), "INJECTION": p}
            for ids in batch
        ]

    clf._score_batch = score_batch

    scores, n = clf.scores([10, 20, 30, 40, 50])

    assert seen == [[[0, 10, 20, 30, 2]], [[0, 30, 40, 50, 2]]]
    assert n == 2
    assert scores == pytest.approx({"SAFE": 0.1, "INJECTION": 0.9})


def test_score_batch_pads_and_masks():
    clf = object.__new__(OnnxClassifier)
    clf.labels, clf.multi_label = {0: "SAFE", 1: "INJECTION"}, False
    clf.input_names = {"input_ids", "attention_mask"}
    fed = {}

    def run(_, inputs):
        fed.update(inputs)
        return [np.array([[0.0, 0.0], [0.0, np.log(3)]])]

    clf.session = Mock(run=run)

    out = clf._score_batch([[5, 6, 7], [8]])

    assert fed["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert fed["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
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

    clf.session.run.side_effect = Exception("other")
    with pytest.raises(Exception, match="other"):
        clf._score_batch([[1, 2]])
