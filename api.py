
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.inference import get_analyzer


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.analyzer = get_analyzer()

    yield


app = FastAPI(
    title="CustomerFeedbackAI API",
    description=(
        "NLP-based sentiment analysis, complaint classification "
        "and priority prediction."
    ),
    version="1.0.0",
    lifespan=lifespan
)


class CustomerMetadata(BaseModel):

    channel: str = Field(
        min_length=1,
        max_length=100
    )

    customer_type: str = Field(
        min_length=1,
        max_length=100
    )

    order_value: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    days_as_customer: int = Field(ge=0)


class FeedbackRequest(BaseModel):

    feedback: str = Field(
        min_length=1,
        max_length=5000
    )

    include_ann: bool = False

    metadata: CustomerMetadata | None = None


class BatchRequest(BaseModel):

    feedbacks: list[str] = Field(
        min_length=1,
        max_length=1000
    )


class Prediction(BaseModel):

    label: str
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    model: str | None = None


class FeedbackResponse(BaseModel):

    feedback: str

    sentiment: Prediction
    complaint_type: Prediction
    priority: Prediction

    ann_priority: Prediction | None = None

    latency_ms: float


@app.get("/")
def root():

    return {
        "name": "CustomerFeedbackAI",
        "version": "1.0.0",
        "documentation": "/docs"
    }


@app.get("/health")
def health(request: Request):

    return {
        "status": "healthy",
        "models_loaded": hasattr(
            request.app.state,
            "analyzer"
        )
    }


@app.get("/v1/models")
def models(request: Request):

    analyzer = request.app.state.analyzer

    return {
        "sentiment": type(
            analyzer.sentiment_model
            .named_steps["classifier"]
        ).__name__,

        "complaint_type": type(
            analyzer.complaint_model
            .named_steps["classifier"]
        ).__name__,

        "priority": type(
            analyzer.priority_model
            .named_steps["classifier"]
        ).__name__,

        "experimental": [
            "Text-only ANN",
            "Combined ANN"
        ]
    }


@app.post(
    "/v1/analyze",
    response_model=FeedbackResponse,
    response_model_exclude_none=True
)
def analyze(
    payload: FeedbackRequest,
    request: Request
):

    analyzer = request.app.state.analyzer

    try:

        return analyzer.analyze(
            text=payload.feedback,
            include_ann=payload.include_ann,
            metadata=(
                payload.metadata.model_dump()
                if payload.metadata
                else None
            )
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Prediction failed."
        ) from exc


@app.post("/v1/analyze/batch")
def analyze_batch(
    payload: BatchRequest,
    request: Request
):

    analyzer = request.app.state.analyzer

    try:

        results = analyzer.analyze_batch(
            payload.feedbacks
        )

        successful = sum(
            item["error"] is None
            for item in results
        )

        return {
            "total": len(results),
            "successful": successful,
            "failed": len(results) - successful,
            "results": results
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed."
        ) from exc
