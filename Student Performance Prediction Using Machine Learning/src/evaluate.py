from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    print(f"Mean Absolute Error : {mae:.2f}")
    print(f"Mean Squared Error  : {mse:.2f}")
    print(f"Root Mean Squared Error : {rmse:.2f}")
    print(f"R² Score : {r2:.4f}")

    print("=" * 50)