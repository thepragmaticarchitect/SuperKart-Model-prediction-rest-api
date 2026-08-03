import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, request

FEATURE_COLUMNS = [
    "Product_Weight",
    "Product_Sugar_Content",
    "Product_Allocated_Area",
    "Product_MRP",
    "Store_Size",
    "Store_Location_City_Type",
    "Store_Type",
    "Product_Id_char",
    "Store_Age_Years",
    "Product_Type_Category",
]

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        Path(__file__).resolve().parent
        / "model"
        / "superkart_sales_forecast_model.joblib",
    )
)

app = Flask(__name__)
model = joblib.load(MODEL_PATH)


def _normalize_record(payload: dict[str, Any]) -> dict[str, Any]:
    missing = [column for column in FEATURE_COLUMNS if column not in payload]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    record = {column: payload[column] for column in FEATURE_COLUMNS}

    # Normalize the abbreviated category found in the original source data.
    if record["Product_Sugar_Content"] == "reg":
        record["Product_Sugar_Content"] = "Regular"

    numeric_fields = [
        "Product_Weight",
        "Product_Allocated_Area",
        "Product_MRP",
        "Store_Age_Years",
    ]
    for field in numeric_fields:
        try:
            record[field] = float(record[field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be numeric") from exc

    if record["Product_Weight"] <= 0:
        raise ValueError("Product_Weight must be greater than 0")
    if not 0 <= record["Product_Allocated_Area"] <= 1:
        raise ValueError("Product_Allocated_Area must be between 0 and 1")
    if record["Product_MRP"] <= 0:
        raise ValueError("Product_MRP must be greater than 0")
    if record["Store_Age_Years"] < 0:
        raise ValueError("Store_Age_Years cannot be negative")

    return record


@app.get("/")
def home():
    return jsonify(
        {
            "service": "SuperKart Sales Forecast API",
            "status": "running",
            "prediction_endpoint": "/v1/predict",
            "health_endpoint": "/health",
        }
    )


@app.get("/health")
def health():
    return jsonify({"status": "healthy", "model_loaded": True})


@app.post("/v1/predict")
def predict_sales():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    try:
        record = _normalize_record(payload)
        sample = pd.DataFrame([record], columns=FEATURE_COLUMNS)
        prediction = float(model.predict(sample)[0])
        prediction = max(prediction, 0.0)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # Avoid exposing internal stack traces to API users.
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed", "detail": str(exc)}), 500

    return jsonify(
        {
            "predicted_sales_revenue": round(prediction, 2),
            "currency": "dataset currency units",
            "input": record,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
