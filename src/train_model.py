import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_x", type=str, required=True, help="Path to X_train CSV")
    parser.add_argument("--train_y", type=str, required=True, help="Path to y_train CSV")
    parser.add_argument("--outdir", type=str, required=True, help="Directory to save the model")
    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.outdir, exist_ok=True)

    # Load training data
    X_train = pd.read_csv(args.train_x)
    y_train = pd.read_csv(args.train_y)

    # Flatten y_train if it's a DataFrame with one column
    if y_train.shape[1] == 1:
        y_train = y_train.iloc[:, 0]

    # Train the model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Save the model
    model_path = os.path.join(args.outdir, "linear_regression_model.pkl")
    joblib.dump(model, model_path)

    print(f"✅ Model trained and saved to {model_path}")
    print("📊 Coefficients:", model.coef_)
    print("📈 Intercept:", model.intercept_)

if __name__ == "__main__":
    main()
