# Container for Render (free web service) or any Docker host.
FROM python:3.13-slim
WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY models ./models
# The BERT model is stored compressed (GitHub web uploads are limited to 25 MB per file)
RUN gunzip -f models/bert/model_int8.onnx.gz
ENV MODELS_DIR=/code/models
# Render provides the port in $PORT (default 10000)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
