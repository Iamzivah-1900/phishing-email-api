# Phishing Email Detection API (FastAPI)

Academic research prototype - not an official product of any bank.

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Which of the five models are loaded |
| POST | `/predict` | Classify an email |
| GET | `/docs` | Interactive API documentation |

Request:
```json
{"subject": "Your account requires verification", "body": "Please review your account notification.", "model": "svm"}
```
`model` must be one of `naive_bayes`, `logistic_regression`, `svm`, `random_forest`, `bert`. `subject` may be empty (max 1,000 chars); `body` is required (max 50,000 chars).

Response:
```json
{"prediction": "phishing", "model": "svm", "model_name": "Support Vector Machine", "confidence": 0.98,
 "confidence_type": "platt_calibrated_probability", "message": "...", "disclaimer": "..."}
```
Errors: `422` invalid input (the submitted text is never echoed back), `413` request too large, `503` selected model not loaded, `500` internal error.

## Folder contents
```
app/            FastAPI code (main, routes, schemas, prediction, model_loader, preprocessing)
models/         naive_bayes/, logistic_regression/, svm/, random_forest/ (joblib pipelines), bert/ (add from Colab)
Dockerfile      container definition (port 7860)
requirements.txt
test_api.py     automated tests using the real models
```

## Environment variables
| Variable | Default | Meaning |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Comma-separated list of front-end origins allowed by CORS (set to your Base44 app URL) |
| `LOAD_BERT` | `true` | Set `false` to run without BERT |
| `MAX_REQUEST_BYTES` | `200000` | Request size limit |
| `MODELS_DIR` | `./models` | Where model files are |

## Run locally
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --port 8000
python test_api.py
```

## Deploy on Render (free web service)
Hugging Face now charges for Docker Spaces, so the API is deployed on Render's free tier (512 MB RAM, 0.1 CPU).
BERT-small runs as an 8-bit ONNX model (notebook 10) because PyTorch does not fit in 512 MB; the complete API with
all five models peaked at 361 MB in testing.

1. Upload the deployment folder (`Dockerfile.render` renamed to `Dockerfile`, `requirements.txt`, `README.md`, `app/`,
   `models/` with `models/bert/model_int8.onnx.gz`) to a public GitHub repository.
2. Render dashboard -> New -> Web Service -> connect GitHub -> select the repository.
3. Language/Runtime: Docker. Instance type: Free. Create Web Service.
4. Wait for "Your service is live". The URL looks like `https://<name>.onrender.com`. Check `/health`: all five models `true`.
5. Optional: Environment -> add `ALLOWED_ORIGINS` = your Base44 app URL.

Free services sleep after 15 minutes without requests; the first request afterwards takes about a minute.
Open `/health` a few minutes before a demonstration.
