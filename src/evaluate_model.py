import argparse
import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to trained model")
    parser.add_argument("--test_x", type=str, required=True, help="Path to X_test CSV")
    parser.add_argument("--test_y", type=str, required=True, help="Path to y_test CSV")
    parser.add_argument("--outdir", type=str, required=True, help="Directory to save evaluation results")
    args = parser.parse_args()

    # Create output directory if not exists
    os.makedirs(args.outdir, exist_ok=True)

    # Load model
    model = joblib.load(args.model)

    # Load data
    X_test = pd.read_csv(args.test_x)
    y_test = pd.read_csv(args.test_y)

    # Predict
    y_pred = model.predict(X_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Save results
    results = {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2_Score": r2
    }
    results_df = pd.DataFrame([results])
    results_df.to_csv(os.path.join(args.outdir, "evaluation.csv"), index=False)

    print("✅ Evaluation complete. Results saved to evaluation.csv")
    print(results_df)

if __name__ == "__main__":
    main()

