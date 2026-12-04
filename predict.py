import json
import os
import pickle
from http.server import BaseHTTPRequestHandler
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "titanic_svm_pipeline.pkl")

_cached_model = None


def get_model():
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "titanic_svm_pipeline.pkl not found in project root. "
            "Export your fitted Pipeline([('preprocessor', model), ('classifier', svclassifier)]) "
            "from Colab and place titanic_svm_pipeline.pkl in the project root before deploying."
        )

    with open(MODEL_PATH, "rb") as f:
        loaded = pickle.load(f)

    if not hasattr(loaded, "predict"):
        raise TypeError(
            f"Loaded object ({type(loaded).__name__}) has no predict() method. "
            "Make sure you saved the full fitted Pipeline (ColumnTransformer + SVC), "
            "not only the ColumnTransformer."
        )

    _cached_model = loaded
    return _cached_model


def predict_survival(data: dict) -> dict:
    model = get_model()

    row = pd.DataFrame([{
        "Sex": str(data.get("Sex", "male")).strip().lower(),
        "Age": float(data.get("Age", 28.0)),
        "Fare": float(data.get("Fare", 15.5)),
        "Pclass": int(data.get("Pclass", 3)),
        "Parch": int(data.get("Parch", 0)),
        "SibSp": int(data.get("SibSp", 0)),
        "Embarked": str(data.get("Embarked", "S")).strip().upper(),
    }])

    pred = int(model.predict(row)[0])
    survived = pred == 1

    return {
        "survived": pred,
        "prediction": "Prediction: Survived (1)" if survived else "Prediction: Did Not Survive (0)",
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        self._send_json(200, {
            "status": "ok",
            "endpoint": "/api/predict",
            "model_present": os.path.exists(MODEL_PATH),
        })

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            data = json.loads(raw_body.decode("utf-8"))

            result = predict_survival(data)
            self._send_json(200, result)
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON in request body"})
        except Exception as e:
            self._send_json(500, {"error": str(e)})
