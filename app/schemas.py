from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

ModelId = Literal["naive_bayes", "logistic_regression", "svm", "random_forest", "bert"]

MAX_SUBJECT_CHARS = 1_000
MAX_BODY_CHARS = 50_000


class PredictRequest(BaseModel):
    subject: str = Field(default="", max_length=MAX_SUBJECT_CHARS, description="Email subject (may be empty)")
    body: str = Field(..., max_length=MAX_BODY_CHARS, description="Email body text")
    model: ModelId = Field(..., description="Which trained model to use")

    @field_validator("body")
    @classmethod
    def body_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("body must contain text")
        return v

    model_config = {"json_schema_extra": {"examples": [{
        "subject": "Your account requires verification",
        "body": "Please review your account notification.",
        "model": "random_forest"}]}}


class PredictResponse(BaseModel):
    prediction: Literal["phishing", "legitimate"]
    model: ModelId
    model_name: str
    confidence: Optional[float] = Field(None, description="Probability (0-1) the model assigns to its predicted class; null if not supported")
    confidence_type: Optional[str] = None
    message: str
    disclaimer: str = ("Automated predictions can be wrong. This is an academic research prototype, "
                       "not an official product of any bank.")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_loaded: dict[str, bool]
    errors: dict[str, str] = {}
