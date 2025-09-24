import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Load dataset (make sure creditcard.csv is in the same folder)
data = pd.read_csv("creditcard.csv.zip")

# 2. Features (X) and Target (y)
X = data.drop("Class", axis=1)   # all columns except "Class"
y = data["Class"]                # target column

# 3. Split data into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Save trained model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as model.pkl")
