import pandas as pd

df = pd.read_csv("artifacts/clean/house_prices_clean.csv")

# X = features, Y = target
X = df[["sqft", "bedrooms", "bathrooms"]]
y = df[["price"]]

X.to_csv("artifacts/clean/train_x.csv", index=False)
y.to_csv("artifacts/clean/train_y.csv", index=False)

print("✅ train_x.csv and train_y.csv created successfully in artifacts/clean/")
