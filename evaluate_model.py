# evaluate_model.py
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score

model = joblib.load("credit_card_fraud_model.pkl")
df = pd.read_csv("creditcard.csv.zip")
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

probs = model.predict_proba(X_test)[:,1]
preds = model.predict(X_test)

print("Confusion matrix:")
print(confusion_matrix(y_test, preds))
print("\nClassification report:")
print(classification_report(y_test, preds, digits=4))
print("\nROC-AUC:", roc_auc_score(y_test, probs))
print("PR-AUC (Average Precision):", average_precision_score(y_test, probs))
