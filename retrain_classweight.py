# retrain_classweight.py
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score

df = pd.read_csv("creditcard.csv.zip")
X = df.drop("Class", axis=1)
y = df["Class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
print("Training model with class_weight='balanced' ...")
model.fit(X_train, y_train)

joblib.dump(model, "model_classweight.pkl")
probs = model.predict_proba(X_test)[:,1]
preds = model.predict(X_test)

print("\nClassification report:")
print(classification_report(y_test, preds, digits=4))
print("\nROC-AUC:", roc_auc_score(y_test, probs))
print("PR-AUC (Average Precision):", average_precision_score(y_test, probs))
print("\nSaved model as model_classweight.pkl")
