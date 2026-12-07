"""FastAPI service for the phishing email detection research prototype.

Run locally:   uvicorn app.main:app --host 0.0.0.0 --port 8000   (from the backend/ folder)
Docs:          http://localhost:8000/docs
"""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .model_loader import registry
from .routes import router

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

MAX_REQUEST_BYTES = int(os.getenv("MAX_REQUEST_BYTES", 200_000))
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.load_all()
    yield


app = FastAPI(
    title="Phishing Email Detection API",
    description=("Academic research prototype. Classifies an email (subject + body) as phishing or legitimate using one of "
                 "five trained models: naive_bayes, logistic_regression, svm, random_forest, bert. "
                 "Not an official product of GTBank, Access Bank, Zenith Bank or any other bank."),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST", "OPTIONS"],
                   allow_headers=["Content-Type"], allow_credentials=False)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_REQUEST_BYTES:
        return JSONResponse(status_code=413, content={"detail": f"Request too large (limit {MAX_REQUEST_BYTES} bytes)."})
    return await call_next(request)


@app.get("/", include_in_schema=False)
def root():
    return {"service": "Phishing Email Detection API", "docs": "/docs", "health": "/health", "predict": "POST /predict"}


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Do not echo the submitted email text back in error responses
    errors = [{"field": ".".join(str(p) for p in e.get("loc", [])[1:]), "message": e.get("msg", "invalid")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Invalid request", "errors": errors})


app.include_router(router)
