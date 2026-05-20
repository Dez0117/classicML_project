from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, status

from src.common.config import get_settings
from src.common.logging import get_logger
from src.inference.schemas import ErrorResponse, HealthResponse, PredictRequest, PredictResponse, ReloadResponse
from src.inference.service import ModelNotAvailableError, PredictionService

logger = get_logger(__name__)

settings = get_settings()
service = PredictionService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        logger.info("Loading latest production model during startup")
        service.load_latest_production_model()
    except ModelNotAvailableError:
        logger.warning("Inference service started without a production model")
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error while loading startup model")
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    loaded_model = service.loaded_model
    return HealthResponse(
        status="ok" if loaded_model else "degraded",
        model_loaded=loaded_model is not None,
        model_version=loaded_model.version if loaded_model else None,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def predict(request: PredictRequest) -> PredictResponse:
    try:
        predictions, probabilities = service.predict(request.rows)
    except ModelNotAvailableError as exc:
        logger.warning("Prediction rejected because model is unavailable")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Prediction rejected because input is invalid detail=%s", exc)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Prediction failed detail=%s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    loaded_model = service.loaded_model
    assert loaded_model is not None
    return PredictResponse(
        model_version=loaded_model.version,
        algorithm=loaded_model.bundle.algorithm,
        predictions=predictions,
        probabilities=probabilities,
    )


@app.post(
    "/reload-model",
    response_model=ReloadResponse,
    responses={500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def reload_model() -> ReloadResponse:
    try:
        loaded_model = service.load_latest_production_model()
    except ModelNotAvailableError as exc:
        logger.warning("Reload failed because no production model is available")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Reload failed unexpectedly")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Model reload failed") from exc

    return ReloadResponse(status="reloaded", model_version=loaded_model.version)


def run() -> None:
    uvicorn.run("src.inference.app:app", host=settings.inference_host, port=settings.inference_port, reload=False)

