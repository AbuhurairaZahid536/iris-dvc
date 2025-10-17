from sklearn.datasets import load_iris
import pandas as pd
import os

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Load the Iris dataset
data = load_iris(as_frame=True)

# Combine features and target into one dataframe
df = pd.concat([data.data, pd.Series(data.target, name='target')], axis=1)

# Save to CSV
df.to_csv('data/iris.csv', index=False)

print("✅ Data prepared successfully!")
print(f"Dataset shape: {df.shape}")
print(f"Saved to: data/iris.csv")