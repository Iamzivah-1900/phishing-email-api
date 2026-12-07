from .model_loader import CONFIDENCE_TYPES, MODEL_NAMES, registry
from .preprocessing import combine_subject_body


class ModelUnavailable(Exception):
    pass


def predict(subject: str, body: str, model_id: str) -> dict:
    text = combine_subject_body(subject, body)     # identical preparation to training

    if model_id == "bert":
        if registry.bert is None:
            raise ModelUnavailable(registry.errors.get("bert", "BERT model is not loaded"))
        p_phish = float(registry.bert.phishing_probability([text])[0])   # max 256 tokens, as in training
        label = int(p_phish >= 0.5)
    else:
        pipeline = registry.classical.get(model_id)
        if pipeline is None:
            raise ModelUnavailable(registry.errors.get(model_id, f"{model_id} is not loaded"))
        label = int(pipeline.predict([text])[0])
        p_phish = float(pipeline.predict_proba([text])[0, 1])

    prediction = "phishing" if label == 1 else "legitimate"
    confidence = p_phish if label == 1 else 1.0 - p_phish
    message = ("The selected model classified this email as potentially phishing. Do not click links, open attachments "
               "or share passwords, PINs or OTPs; contact your bank through its official channels."
               if label == 1 else
               "The selected model classified this email as legitimate. Stay cautious: automated checks can miss phishing.")
    return {
        "prediction": prediction,
        "model": model_id,
        "model_name": MODEL_NAMES[model_id],
        "confidence": round(confidence, 4),
        "confidence_type": CONFIDENCE_TYPES[model_id],
        "message": message,
    }
