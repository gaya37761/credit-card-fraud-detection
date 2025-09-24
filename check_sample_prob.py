# check_sample_prob.py
import joblib
import pandas as pd

model = joblib.load("credit_card_fraud_model.pkl")
df = pd.read_csv("creditcard.csv.zip")
X = df.drop("Class", axis=1)
y = df["Class"]

# pick the same sample you used (use same random_state)
sample = X.sample(1, random_state=42)
prob = model.predict_proba(sample)[0][1] * 100.0
pred = model.predict(sample)[0]

print("Sample (Time, Amount):")
print(sample[["Time", "Amount"]].to_string(index=False))
print(f"\nPredicted class: {pred} (1=fraud, 0=not fraud)")
print(f"Predicted fraud probability: {prob:.2f}%")
