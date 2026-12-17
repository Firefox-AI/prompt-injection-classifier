"""Ray Serve app for ONNX text classification.

Loads every model in `env.MODELS` and picks one per request by the
`model_name` alias. The chart points at this module via serveConfig.import_path:
    prompt_injection_classifier.service:deployment
"""

import logging
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from ray import serve
from ray.serve.schema import LoggingConfig

# Module reference, not `env` itself: @serve.ingress pickles this class with a
# copy of its globals, and tests patch config.env.
from prompt_injection_classifier import config

app = FastAPI(title="prompt-injection-classifier")
_log = logging.getLogger(__name__)

OOM_DETAIL = "Classifier is temporarily out of memory. Please try again later."
# Generous upper bound, used to reject huge bodies before tokenizing them.
MAX_CHARS_PER_TOKEN = 10


class ClassifyRequest(BaseModel):
    model_name: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    # Tokens each window shares with the one before.
    overlap: int = Field(128, ge=0)


class Window(BaseModel):
    start: int
    end: int
    tokens: int
    scores: dict[str, float]


class ClassifyResponse(BaseModel):
    model_name: str
    offset_unit: Literal["utf-16"] = "utf-16"
    windows: list[Window]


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
            413: {"description": "Windows over MAX_REQUEST_TOKENS in total"},
            422: {"description": "Invalid body, or overlap too large for the model"},
            503: {"description": "Insufficient memory for inference"},
        },
    )
    def classify(self, req: ClassifyRequest) -> ClassifyResponse:
        """Split `text` into overlapping windows the model fits and score each.

        Windows come back in text order, each with its [start, end) in UTF-16
        code units (`text.slice(start, end)` in JS) and every label of the
        model with its score. The caller aggregates them.
        """
        classifier = self.classifiers.get(req.model_name)
        if classifier is None:
            raise HTTPException(
                400, f"Unknown model_name. Available: {', '.join(self.classifiers)}"
            )
        body = classifier.window_body
        if req.overlap >= body:
            raise HTTPException(
                422, f"overlap must be below {body} for {req.model_name}."
            )

        limit = config.env.MAX_REQUEST_TOKENS
        too_long = HTTPException(413, f"text needs more than {limit} tokens.")
        if len(req.text) > limit * MAX_CHARS_PER_TOKEN:
            raise too_long
        windows = classifier.windows(req.text, req.overlap)
        if sum(len(ids) for _, _, ids in windows) > limit:
            raise too_long

        try:
            scores = classifier.scores([ids for _, _, ids in windows])
        except MemoryError:
            raise HTTPException(503, OOM_DETAIL) from None

        return ClassifyResponse(
            model_name=req.model_name,
            windows=[
                Window(start=start, end=end, tokens=len(ids), scores=s)
                for (start, end, ids), s in zip(windows, scores)
            ],
        )


deployment = ClassifierService.bind()  # ty: ignore [unresolved-attribute]
