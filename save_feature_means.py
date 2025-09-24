# save_feature_means.py
import pandas as pd
df = pd.read_csv("creditcard.csv.zip")
means = df.drop(columns=['Class']).mean()
means.to_csv("feature_means.csv", header=True)
print("Saved feature_means.csv")
