from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train_model import train_models
from src.evaluate import evaluate_model
from src.save_model import save_model


def main():

    print("=" * 60)
    print("STUDENT PERFORMANCE PREDICTION SYSTEM")
    print("=" * 60)

    print("\nStep 1 : Loading Dataset...")
    data = load_data()

    print("\nStep 2 : Preprocessing...")
    X_train, X_test, y_train, y_test = preprocess_data(data)

    print("\nStep 3 : Training Models...")
    best_model = train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nStep 4 : Saving Model...")
    save_model(best_model)

    print("\nStep 5 : Evaluation...")
    evaluate_model(best_model, X_test, y_test)

    print("\nProject Completed Successfully")


if __name__ == "__main__":
    main()