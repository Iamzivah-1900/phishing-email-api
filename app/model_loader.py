"""Loads the trained models ONCE at start-up. Models are never trained by the API."""
import logging
import os
from pathlib import Path

import joblib

log = logging.getLogger("phishing_api")

MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parents[1] / "models"))
LOAD_BERT = os.getenv("LOAD_BERT", "true").lower() == "true"

MODEL_NAMES = {
    "naive_bayes": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "svm": "Support Vector Machine",
    "random_forest": "Random Forest",
    "bert": "BERT-small (fine-tuned; 8-bit ONNX for deployment)",
}

# How each model's confidence value is obtained (see documentation/model_development)
CONFIDENCE_TYPES = {
    "naive_bayes": "naive_bayes_posterior_probability",
    "logistic_regression": "logistic_probability",
    "svm": "platt_calibrated_probability",
    "random_forest": "fraction_of_tree_votes",
    "bert": "softmax_probability",
}


class ModelRegistry:
    def __init__(self):
        self.classical = {}
        self.bert = None          # BertOnnxClassifier
        self.errors = {}

    def load_all(self):
        for key in ["naive_bayes", "logistic_regression", "svm", "random_forest"]:
            path = MODELS_DIR / key / f"{key}_pipeline.joblib"
            try:
                self.classical[key] = joblib.load(path)
                log.info("loaded %s", key)
            except Exception as e:      # keep serving the other models
                self.errors[key] = f"{type(e).__name__}: {e}"
                log.error("could not load %s from %s: %s", key, path, e)
        if LOAD_BERT:
            self._load_bert()
        else:
            self.errors["bert"] = "BERT loading disabled (LOAD_BERT=false)"

    def _load_bert(self):
        path = MODELS_DIR / "bert"
        try:
            # ONNX Runtime + tokenizers: fits a 512 MB free server (PyTorch does not). See notebook 10.
            from .bert_onnx import BertOnnxClassifier
            self.bert = BertOnnxClassifier(path, os.getenv("BERT_ONNX_FILE", "model_int8.onnx"),
                                           threads=int(os.getenv("BERT_THREADS", "1")))
            log.info("loaded bert (onnx)")
        except Exception as e:
            self.errors["bert"] = f"{type(e).__name__}: {e}"
            log.error("could not load bert from %s: %s", path, e)

    def status(self):
        loaded = {k: k in self.classical for k in ["naive_bayes", "logistic_regression", "svm", "random_forest"]}
        loaded["bert"] = self.bert is not None
        return loaded


registry = ModelRegistry()
