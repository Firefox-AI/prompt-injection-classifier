"""Ray Serve app for ONNX text classification.

Loads every model in `env.MODELS` and picks one per request by the
`model_name` alias. The chart points at this module via serveConfig.import_path:
    prompt_injection_classifier.service:deployment
"""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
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


class Chunk(BaseModel):
    id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class ClassifyRequest(BaseModel):
    model_name: str = Field(..., min_length=1)
    chunks: list[Chunk] = Field(..., min_length=1, max_length=MAX_BATCH)

    @field_validator("chunks")
    @classmethod
    def unique_ids(cls, chunks: list[Chunk]) -> list[Chunk]:
        if len({c.id for c in chunks}) < len(chunks):
            raise ValueError("chunk ids must be unique")
        return chunks


class ChunkResult(BaseModel):
    id: str
    scores: dict[str, float]
    tokens: int


class ClassifyResponse(BaseModel):
    model_name: str
    chunks: list[ChunkResult]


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
            413: {
                "description": "A chunk is over the model max length, or all chunks over MAX_REQUEST_TOKENS"
            },
            503: {"description": "Insufficient memory for inference"},
        },
    )
    def classify(self, req: ClassifyRequest) -> ClassifyResponse:
        """Score each chunk with the model named by the `model_name` alias.

        Chunks come back in request order, each with its `id` and every label
        of the model with its score.
        """
        classifier = self.classifiers.get(req.model_name)
        if classifier is None:
            raise HTTPException(
                400, f"Unknown model_name. Available: {', '.join(self.classifiers)}"
            )

        limit = config.env.MAX_REQUEST_TOKENS
        too_long = HTTPException(413, f"chunks have more than {limit} tokens in total.")
        texts = [c.text for c in req.chunks]
        if sum(map(len, texts)) > limit * MAX_CHARS_PER_TOKEN:
            raise too_long
        encoded = classifier.encode(texts)
        if sum(map(len, encoded)) > limit:
            raise too_long
        for chunk, ids in zip(req.chunks, encoded):
            if len(ids) > classifier.max_tokens:
                raise HTTPException(
                    413,
                    f"chunk {chunk.id!r} has {len(ids)} tokens, "
                    f"{req.model_name} takes up to {classifier.max_tokens}.",
                )

        try:
            scores = classifier.scores(encoded)
        except MemoryError:
            raise HTTPException(503, OOM_DETAIL) from None

        return ClassifyResponse(
            model_name=req.model_name,
            chunks=[
                ChunkResult(id=c.id, scores=s, tokens=len(ids))
                for c, ids, s in zip(req.chunks, encoded, scores)
            ],
        )


deployment = ClassifierService.bind()  # ty: ignore [unresolved-attribute]
