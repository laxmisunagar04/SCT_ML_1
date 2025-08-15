import pandas as pd
import argparse
import os

def clean_data(input_path, output_dir):
    df = pd.read_csv(input_path)

    # Example cleaning: drop rows with missing values
    df = df.dropna()

    # Save cleaned file
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "house_prices_clean.csv")
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to raw data CSV")
    parser.add_argument("--outdir", required=True, help="Directory to save cleaned CSV")
    args = parser.parse_args()

    clean_data(args.data, args.outdir)
