import os
import joblib


def save_model(model):

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/student_performance_model.pkl")

    print("✅ Model Saved Successfully!")
    print("Location : models/student_performance_model.pkl")