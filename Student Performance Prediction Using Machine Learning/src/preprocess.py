from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os


def preprocess_data(data):

    data = data.copy()
    data.dropna(inplace=True)

    categorical_columns = data.select_dtypes(include=["object"]).columns

    encoders = {}

    for column in categorical_columns:
        encoder = LabelEncoder()
        data[column] = encoder.fit_transform(data[column])
        encoders[column] = encoder

    X = data.drop("Exam_Score", axis=1)
    y = data["Exam_Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    os.makedirs("models", exist_ok=True)

    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoders, "models/encoders.pkl")

    print("✅ Data Preprocessing Completed!")

    return X_train, X_test, y_train, y_test