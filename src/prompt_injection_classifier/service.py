"""Ray Serve app for ONNX text classification.

Loads every model in `env.MODELS` and picks one per request by the
`model_name` alias. The chart points at this module via serveConfig.import_path:
    prompt_injection_classifier.service:deployment
"""

import logging
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from ray import serve
from ray.serve.schema import LoggingConfig

# Module reference, not `env` itself: @serve.ingress pickles this class with a
# copy of its globals, and tests patch config.env.
from prompt_injection_classifier import config

app = FastAPI(title="prompt-injection-classifier")
_log = logging.getLogger(__name__)

OOM_DETAIL = "Classifier is temporarily out of memory. Please try again later."
MAX_BATCH = 64
# Generous upper bound, used to reject huge bodies before tokenizing them.
MAX_CHARS_PER_TOKEN = 10


class ClassifyRequest(BaseModel):
    model_name: str = Field(..., min_length=1)
    texts: list[Annotated[str, StringConstraints(min_length=1)]] = Field(
        ..., min_length=1, max_length=MAX_BATCH
    )


class ClassifyResult(BaseModel):
    scores: dict[str, float]
    tokens: int
    windows: int


class ClassifyResponse(BaseModel):
    model_name: str
    results: list[ClassifyResult]


# Error logs never include exception text, because it can carry the user's input.
@app.middleware("http")
async def log_errors(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        _log.error("Unhandled Classifier request failure")
        return JSONResponse({"detail": "Internal Server Error"}, status_code=500)
    if response.status_code >= 400:
        _log.error("Classifier request failed with status %s", response.status_code)
    return response


@serve.deployment(
    # One request per replica, so BATCH_TOKENS bounds GPU memory.
    max_ongoing_requests=1,
    ray_actor_options={
        "num_cpus": config.env.INTRA_OP_THREADS,
        "num_gpus": int(config.env.DEVICE == "cuda"),
    },
    logging_config=LoggingConfig(enable_access_log=False),
)
@serve.ingress(app)
class ClassifierService:
    def __init__(self) -> None:
        from prompt_injection_classifier.model import OnnxClassifier

        if not config.env.MODELS:
            raise ValueError("MODELS is empty: set it to the model pool as JSON")
        self.classifiers = {}
        for name, spec in config.env.MODELS.items():
            _log.info("loading model name=%s source=%s", name, spec.source)
            self.classifiers[name] = OnnxClassifier(spec)

    # Don't use async here - allows Ray to manage worker threadpools
    @app.post(
        "/classify",
        responses={
            400: {"description": "Unknown model_name"},
            413: {"description": "Texts exceed MAX_REQUEST_TOKENS in total"},
            503: {"description": "Insufficient memory for inference"},
        },
    )
    def classify(self, req: ClassifyRequest) -> ClassifyResponse:
        """Score each text with the model named by the `model_name` alias.

        Texts longer than the model's context are split into overlapping windows.
        `scores` holds every label of the model with its highest score across the
        windows.
        """
        classifier = self.classifiers.get(req.model_name)
        if classifier is None:
            raise HTTPException(
                400, f"Unknown model_name. Available: {', '.join(self.classifiers)}"
            )

        limit = config.env.MAX_REQUEST_TOKENS
        too_long = HTTPException(413, f"texts have more than {limit} tokens in total.")
        if sum(map(len, req.texts)) > limit * MAX_CHARS_PER_TOKEN:
            raise too_long
        encoded = [classifier.encode(text) for text in req.texts]
        if sum(map(len, encoded)) > limit:
            raise too_long

        try:
            results = []
            for ids in encoded:
                scores, n_windows = classifier.scores(ids)
                results.append(
                    ClassifyResult(scores=scores, tokens=len(ids), windows=n_windows)
                )
        except MemoryError:
            raise HTTPException(503, OOM_DETAIL) from None

        return ClassifyResponse(model_name=req.model_name, results=results)


deployment = ClassifierService.bind()  # ty: ignore [unresolved-attribute]
