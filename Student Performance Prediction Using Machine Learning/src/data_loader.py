import pandas as pd


def load_data():

    data = pd.read_csv("dataset/StudentPerformanceFactors.csv")

    print("Dataset Loaded Successfully")

    print("\nShape :", data.shape)

    print("\nColumns :")

    print(data.columns.tolist())

    print("\nFirst Five Rows")

    print(data.head())

    return data