import logging
import time

from fastapi import APIRouter, HTTPException

from .model_loader import registry
from .prediction import ModelUnavailable, predict
from .schemas import HealthResponse, PredictRequest, PredictResponse

log = logging.getLogger("phishing_api")
router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="Service and model availability")
def health():
    loaded = registry.status()
    return {"status": "ok" if all(loaded.values()) else "degraded", "models_loaded": loaded, "errors": registry.errors}


@router.post("/predict", response_model=PredictResponse, summary="Classify an email as phishing or legitimate")
def predict_email(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        result = predict(req.subject, req.body, req.model)
    except ModelUnavailable as e:
        raise HTTPException(status_code=503, detail=f"Model '{req.model}' is unavailable: {e}")
    except Exception:
        log.exception("prediction failed for model=%s", req.model)
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")
    # Log metadata only - never the email content
    log.info("predict model=%s result=%s chars=%d ms=%.1f", req.model, result["prediction"],
             len(req.subject) + len(req.body), 1000 * (time.perf_counter() - t0))
    return result
