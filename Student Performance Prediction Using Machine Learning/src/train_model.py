from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


def train_models(X_train, X_test, y_train, y_test):

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    best_model = None
    best_score = -1

    print("\n==============================")
    print("MODEL COMPARISON")
    print("==============================")

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        score = r2_score(y_test, predictions)

        print(f"{name} : R² Score = {score:.4f}")

        if score > best_score:
            best_score = score
            best_model = model

    print("\n==============================")
    print(f"Best Model : {best_model.__class__.__name__}")
    print(f"Best R² Score : {best_score:.4f}")
    print("==============================")

    return best_model