
from pathlib import Path
from functools import lru_cache
from time import perf_counter
import math

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import clean_text


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

FEATURES = [
    "feedback_text",
    "channel",
    "customer_type",
    "order_value",
    "days_as_customer"
]


class FeedbackAnalyzer:

    def __init__(self):

        self.sentiment_model = joblib.load(
            MODELS / "sentiment_pipeline.pkl"
        )

        self.complaint_model = joblib.load(
            MODELS / "complaint_pipeline.pkl"
        )

        self.priority_model = joblib.load(
            MODELS / "priority_baseline.pkl"
        )

    @staticmethod
    def validate_text(text):

        if not isinstance(text, str):
            raise ValueError("Feedback must be a string.")

        text = text.strip()

        if not clean_text(text):
            raise ValueError("Feedback cannot be empty.")

        if len(text) > 5000:
            raise ValueError(
                "Feedback must not exceed 5000 characters."
            )

        return text

    @staticmethod
    def predict_model(model, text):

        label = str(model.predict([text])[0])

        result = {
            "label": label,
            "confidence": None,
            "probabilities": None
        }

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba([text])[0]

            scores = {
                str(cls): float(prob)
                for cls, prob in zip(
                    model.classes_,
                    probabilities
                )
            }

            result["confidence"] = scores[label]
            result["probabilities"] = scores

        return result

    @lru_cache(maxsize=2)
    def load_ann(self, use_metadata=False):

        from tensorflow import keras

        name = (
            "priority_combined_ann"
            if use_metadata
            else "priority_text_ann"
        )

        model = keras.models.load_model(
            MODELS / f"{name}.keras",
            compile=False
        )

        preprocessor = joblib.load(
            MODELS / f"{name}_preprocessor.pkl"
        )

        encoder = joblib.load(
            MODELS / "priority_label_encoder.pkl"
        )

        return model, preprocessor, encoder

    def predict_ann(self, text, metadata=None):

        text = self.validate_text(text)

        use_metadata = metadata is not None

        if use_metadata:

            required = FEATURES[1:]

            if any(key not in metadata for key in required):
                raise ValueError("Incomplete customer metadata.")

            order_value = float(metadata["order_value"])
            days = float(metadata["days_as_customer"])

            if (
                not math.isfinite(order_value)
                or not math.isfinite(days)
                or order_value < 0
                or days < 0
                or not days.is_integer()
            ):
                raise ValueError("Invalid numerical metadata.")

            row = {
                "feedback_text": text,
                "channel": str(metadata["channel"]),
                "customer_type": str(metadata["customer_type"]),
                "order_value": order_value,
                "days_as_customer": int(days)
            }

        else:

            row = {"feedback_text": text}

        model, preprocessor, encoder = self.load_ann(
            use_metadata
        )

        frame = pd.DataFrame([row])

        matrix = preprocessor.transform(frame)

        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()

        matrix = np.asarray(matrix, dtype=np.float32)

        probabilities = model.predict(
            matrix,
            verbose=0
        )[0]

        index = int(np.argmax(probabilities))

        label = str(
            encoder.inverse_transform([index])[0]
        )

        return {
            "label": label,
            "confidence": float(probabilities[index]),
            "probabilities": {
                str(cls): float(prob)
                for cls, prob in zip(
                    encoder.classes_,
                    probabilities
                )
            },
            "model": (
                "Combined ANN"
                if use_metadata
                else "Text-only ANN"
            )
        }

    def analyze(
        self,
        text,
        include_ann=False,
        metadata=None
    ):

        start = perf_counter()

        text = self.validate_text(text)

        result = {
            "feedback": text,

            "sentiment": self.predict_model(
                self.sentiment_model,
                text
            ),

            "complaint_type": self.predict_model(
                self.complaint_model,
                text
            ),

            "priority": self.predict_model(
                self.priority_model,
                text
            )
        }

        if include_ann:

            result["ann_priority"] = self.predict_ann(
                text,
                metadata
            )

        result["latency_ms"] = round(
            (perf_counter() - start) * 1000,
            2
        )

        return result

    def analyze_batch(self, texts):

        if isinstance(texts, str):
            raise ValueError("Expected a collection of feedback texts.")

        texts = list(texts)

        if not texts:
            raise ValueError("No feedback provided.")

        if len(texts) > 1000:
            raise ValueError(
                "Maximum batch size is 1000."
            )

        results = []

        for text in texts:

            try:

                prediction = self.analyze(text)

                results.append({
                    "feedback": text,
                    "sentiment": prediction["sentiment"]["label"],
                    "complaint_type": prediction["complaint_type"]["label"],
                    "priority": prediction["priority"]["label"],
                    "sentiment_score": prediction["sentiment"]["confidence"],
                    "complaint_score": prediction["complaint_type"]["confidence"],
                    "priority_score": prediction["priority"]["confidence"],
                    "error": None
                })

            except ValueError as exc:

                results.append({
                    "feedback": text,
                    "error": str(exc)
                })

        return results


@lru_cache(maxsize=1)
def get_analyzer():

    return FeedbackAnalyzer()


if __name__ == "__main__":

    import json

    analyzer = get_analyzer()

    result = analyzer.analyze(
        "My order arrived late and customer support was unhelpful.",
        include_ann=True
    )

    print(json.dumps(result, indent=4))
