import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import json
import os

# Load parameters from params.yaml
params = yaml.safe_load(open('params.yaml'))

# Create output directories
os.makedirs('model', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

# Load data
print("📊 Loading data...")
df = pd.read_csv('data/iris.csv')

# Split features (X) and target (y)
X = df.drop('target', axis=1)  # Features: petal/sepal measurements
y = df['target']                # Target: species (0, 1, or 2)

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=params['split']['test_size'],
    random_state=params['train']['random_state']
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Create and train the model
print("🤖 Training model...")
model = RandomForestClassifier(
    n_estimators=params['train']['n_estimators'],
    random_state=params['train']['random_state']
)
model.fit(X_train, y_train)

# Make predictions on test set
print("🎯 Evaluating model...")
preds = model.predict(X_test)

# Calculate accuracy
acc = accuracy_score(y_test, preds)

# Save the model
joblib.dump(model, 'model/model.pkl')
print(f"💾 Model saved to: model/model.pkl")

# Save metrics
json.dump({'accuracy': acc}, open('metrics/eval.json', 'w'))
print(f"📈 Accuracy: {acc:.2%}")
print(f"📊 Metrics saved to: metrics/eval.json")