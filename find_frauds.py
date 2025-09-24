import joblib
import pandas as pd

# Load trained model
model = joblib.load("credit_card_fraud_model.pkl")

# Load dataset again to fetch real samples
data = pd.read_csv("creditcard.csv.zip")

# Features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Pick a random sample
sample = X.sample(1, random_state=42)  # change seed for different samples
prediction = model.predict(sample)

print("Sample transaction:\n", sample)
if prediction[0] == 1:
    print("\n⚠️ ALERT: Fraudulent Transaction Detected!")
else:
    print("\n✅ Legit Transaction")
