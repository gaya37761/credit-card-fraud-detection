# app.py (full-featured: Predict + Dashboard)
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("creditcard.csv.zip")

model = load_model()
data = load_data()

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Predict", "Dashboard", "About"])

if page == "Predict":
    st.header("💳 Predict Transaction")
    st.write("Quickly predict if a transaction is likely fraud. (Simple demo uses Time + Amount; model uses all features.)")
    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0, step=10.0)
    with col2:
        time = st.number_input("Transaction Time (seconds)", min_value=0, value=50000, step=1000)

    if st.button("Predict"):
        features = np.zeros((1, 30))
        features[0, 0] = time
        features[0, -1] = amount

        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1] * 100

        st.metric(label="Fraud Probability", value=f"{prob:.2f}%")
        if pred == 1:
            st.error(f"⚠️ Fraudulent Transaction Detected — Risk {prob:.2f}%")
        else:
            st.success(f"✅ Legitimate Transaction — Fraud Risk {prob:.2f}%")

elif page == "Dashboard":
    st.header("📊 Dataset & Model Dashboard")

    # High-level metrics
    total = len(data)
    frauds = data['Class'].sum()
    fraud_rate = 100 * frauds / total
    avg_amount = data['Amount'].mean()
    median_amount = data['Amount'].median()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transactions", f"{total:,}")
    c2.metric("Total frauds", f"{int(frauds):,}", delta=f"{fraud_rate:.3f}%")
    c3.metric("Average amount", f"{avg_amount:.2f}")
    c4.metric("Median amount", f"{median_amount:.2f}")

    st.markdown("---")
    st.subheader("Fraud vs Non-Fraud")
    counts = data['Class'].value_counts()
    fig1, ax1 = plt.subplots()
    ax1.pie(counts, labels=["Legit","Fraud"], autopct="%1.2f%%", startangle=90)
    ax1.axis("equal")
    st.pyplot(fig1)

    st.subheader("Transaction Amount Distribution")
    fig2, ax2 = plt.subplots(figsize=(8,3))
    ax2.hist(data['Amount'], bins=80)
    ax2.set_xlabel("Amount")
    st.pyplot(fig2)

    st.subheader("Top risky transactions (model probability)")
    # compute probabilities on sample (be mindful of time)
    X = data.drop(columns=['Class'])
    probs = model.predict_proba(X)[:,1]
    data_with_prob = data.copy()
    data_with_prob['fraud_prob'] = probs
    top_risky = data_with_prob.sort_values('fraud_prob', ascending=False).head(10)
    st.dataframe(top_risky[['Time','Amount','fraud_prob','Class']].reset_index(drop=True))

    st.subheader("Feature importance (top 10)")
    # If model has feature_importances_
    try:
        fi = model.feature_importances_
        cols = X.columns
        fi_df = pd.DataFrame({"feature": cols, "importance": fi}).sort_values("importance", ascending=False).head(10)
        st.bar_chart(fi_df.set_index('feature')['importance'])
    except Exception as e:
        st.write("Feature importance not available for this model.")

elif page == "About":
    st.header("About this project")
    st.markdown("""
    - Model: RandomForest (trained on Kaggle creditcard dataset)
    - Pages: Predict, Dashboard
    - For portfolio: include README, screenshots, and a short demo video.
    """)


