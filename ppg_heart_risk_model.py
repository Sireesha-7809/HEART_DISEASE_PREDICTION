import joblib
import numpy as np
import pandas as pd
from pathlib import Path


MODEL_PATH = Path("models") / "clinical_ensemble.pkl"


CLINICAL_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Heart disease model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_heart_risk(clinical_data):
    """
    Predict heart-disease risk using the trained clinical ensemble.

    clinical_data must contain all 13 clinical features.
    """

    model = load_model()

    # Convert input to DataFrame
    if isinstance(clinical_data, dict):
        df = pd.DataFrame([clinical_data])
    else:
        df = pd.DataFrame(clinical_data)

    # Check required features
    missing = [
        feature
        for feature in CLINICAL_FEATURES
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing clinical features: " + ", ".join(missing)
        )

    # Keep exactly the features used during training
    X = df[CLINICAL_FEATURES]

    # Prediction
    prediction = int(model.predict(X)[0])

    probabilities = model.predict_proba(X)[0]

    # Class 1 = heart disease
    risk_probability = float(probabilities[1])

    # Risk level
    if risk_probability < 0.30:
        risk_level = "LOW"
    elif risk_probability < 0.60:
        risk_level = "MODERATE"
    else:
        risk_level = "HIGH"

    return {
        "prediction": prediction,
        "risk_probability": risk_probability,
        "risk_percentage": risk_probability * 100,
        "risk_level": risk_level,
    }


if __name__ == "__main__":

    # Test patient
    sample_patient = {
        "age": 55,
        "sex": 1,
        "cp": 1,
        "trestbps": 130,
        "chol": 250,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 0,
        "thal": 3,
    }

    result = predict_heart_risk(sample_patient)

    print()
    print("=" * 45)
    print("       HEART DISEASE RISK PREDICTION")
    print("=" * 45)

    print(f"Prediction       : {result['prediction']}")
    print(
        f"Risk probability : "
        f"{result['risk_percentage']:.1f}%"
    )
    print(f"Risk level       : {result['risk_level']}")

    print("=" * 45)