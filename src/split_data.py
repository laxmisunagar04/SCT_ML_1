import pandas as pd
from sklearn.model_selection import train_test_split
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to cleaned CSV data")
    parser.add_argument("--outdir", type=str, required=True, help="Directory to save split datasets")
    parser.add_argument("--test_size", type=float, default=0.2, help="Fraction of data for test set")
    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.outdir, exist_ok=True)

    # Load cleaned data
    df = pd.read_csv(args.data)

    # Separate features (X) and target (y)
    X = df.drop("price", axis=1)  # all columns except price
    y = df["price"]

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    # Save to CSV
    X_train.to_csv(os.path.join(args.outdir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(args.outdir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(args.outdir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(args.outdir, "y_test.csv"), index=False)

    print(f"✅ Data split complete. Files saved to {args.outdir}")

if __name__ == "__main__":
    main()
