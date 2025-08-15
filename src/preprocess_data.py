import pandas as pd
import os
import argparse

def preprocess_data(data_path, outdir):
    # Load the dataset
    df = pd.read_csv(data_path)

    print("\n=== Original Data ===")
    print(df.head())

    # ----- Step 1: Handle missing values -----
    if df.isnull().sum().sum() > 0:
        print("\nFilling missing values...")
        df = df.fillna(df.mean())  # For numeric
        # For categorical: df['col'] = df['col'].fillna('Unknown')

    # ----- Step 2: Remove duplicates -----
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"\nRemoved {before - after} duplicate rows.")

    # ----- Step 3: Ensure correct data types -----
    # Example: df['price'] = df['price'].astype(float)
    print("\nData types after cleaning:")
    print(df.dtypes)

    # ----- Step 4: Save cleaned dataset -----
    os.makedirs(outdir, exist_ok=True)
    cleaned_path = os.path.join(outdir, "cleaned_data.csv")
    df.to_csv(cleaned_path, index=False)

    print(f"\n✅ Cleaned dataset saved to {cleaned_path}")
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to raw CSV")
    parser.add_argument("--outdir", type=str, required=True, help="Directory to save cleaned data")
    args = parser.parse_args()

    preprocess_data(args.data, args.outdir)
