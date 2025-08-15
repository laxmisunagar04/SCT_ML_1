\
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import TransformedTargetRegressor
import joblib
import matplotlib.pyplot as plt
from utils import save_json

def build_pipeline(numeric_features, poly_degree=1, use_ridge=False, ridge_alpha=1.0, log_target=False):
    # Numeric preprocessor: optional polynomial features then scaling
    steps = []
    if poly_degree and poly_degree > 1:
        steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
    steps.append(("scaler", StandardScaler()))
    preprocessor = ColumnTransformer(
        transformers=[("num", Pipeline(steps), numeric_features)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    model = Ridge(alpha=ridge_alpha, random_state=42) if use_ridge else LinearRegression()
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    if log_target:
        pipe = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe

def plot_pred_vs_actual(y_true, y_pred, outpath):
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.6)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims)  # identity line
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Predicted vs Actual")
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()

def plot_residuals(y_true, y_pred, outpath):
    residuals = y_true - y_pred
    plt.figure()
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual Plot")
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Train a linear regression model for house prices.")
    parser.add_argument("--data", required=True, help="Path to training CSV.")
    parser.add_argument("--target", default="price", help="Target column name.")
    parser.add_argument("--features", nargs="+", default=["sqft", "bedrooms", "bathrooms"], help="Feature column names.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--poly-degree", type=int, default=1, help="Use polynomial features up to this degree (>=1).")
    parser.add_argument("--use-ridge", action="store_true", help="Use Ridge regression (L2 regularization).")
    parser.add_argument("--ridge-alpha", type=float, default=1.0, help="Ridge alpha (if --use-ridge).")
    parser.add_argument("--log-target", action="store_true", help="Model log(price) to reduce skew, predictions auto-exponentiate.")
    parser.add_argument("--model-out", default="artifacts/model.joblib")
    parser.add_argument("--metrics-out", default="artifacts/metrics.json")
    parser.add_argument("--plot1-out", default="artifacts/pred_vs_actual.png")
    parser.add_argument("--plot2-out", default="artifacts/residuals.png")

    args = parser.parse_args()

    df = pd.read_csv(args.data)
    missing = [c for c in [args.target] + args.features if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns in CSV: {missing}")

    X = df[args.features]
    y = df[args.target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    pipe = build_pipeline(
        numeric_features=args.features,
        poly_degree=max(args.poly_degree, 1),
        use_ridge=args.use_ridge,
        ridge_alpha=args.ridge_alpha,
        log_target=args.log_target,
    )

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "n_rows": int(len(df)),
        "features": args.features,
        "poly_degree": int(args.poly_degree),
        "use_ridge": bool(args.use_ridge),
        "log_target": bool(args.log_target),
        "test_size": float(args.test_size),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }
    save_json(args.metrics_out, metrics)

    # Plots
    plot_pred_vs_actual(y_test.values, y_pred, args.plot1_out)
    plot_residuals(y_test.values, y_pred, args.plot2_out)

    # Save model
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.model_out)

    print("Training complete.")
    print(f"Saved model to: {args.model_out}")
    print(f"Metrics: {metrics}")
    print(f"Plots saved to: {args.plot1_out}, {args.plot2_out}")

if __name__ == "__main__":
    main()
