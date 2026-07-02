import joblib
import numpy as np

def predict_score(features):
    model = joblib.load("models/student_performance_model.pkl")

    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)

    return prediction[0]