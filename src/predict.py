\
import argparse
import pandas as pd
import joblib
from pathlib import Path

def predict_single(model, sqft, bedrooms, bathrooms):
    df = pd.DataFrame([{"sqft": sqft, "bedrooms": bedrooms, "bathrooms": bathrooms}])
    pred = model.predict(df)[0]
    return float(pred)

def predict_csv(model, csv_path, out_path):
    df = pd.read_csv(csv_path)
    preds = model.predict(df)
    out = df.copy()
    out["predicted_price"] = preds
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path

def main():
    parser = argparse.ArgumentParser(description="Predict house prices using a trained model.")
    parser.add_argument("--model", required=True, help="Path to joblib model.")
    parser.add_argument("--csv", help="CSV with feature columns to predict on.")
    parser.add_argument("--out", default="artifacts/predictions.csv", help="Output CSV path when using --csv.")
    # Single prediction args:
    parser.add_argument("--sqft", type=float, help="Square footage")
    parser.add_argument("--bedrooms", type=float, help="Bedrooms")
    parser.add_argument("--bathrooms", type=float, help="Bathrooms")

    args = parser.parse_args()
    model = joblib.load(args.model)

    if args.csv:
        path = predict_csv(model, args.csv, args.out)
        print(f"Predictions saved to: {path}")
    else:
        if args.sqft is None or args.bedrooms is None or args.bathrooms is None:
            raise SystemExit("Provide either --csv PATH or all of --sqft, --bedrooms, --bathrooms for single prediction.")
        pred = predict_single(model, args.sqft, args.bedrooms, args.bathrooms)
        print(f"Predicted price: {pred:.2f}")

if __name__ == "__main__":
    main()
