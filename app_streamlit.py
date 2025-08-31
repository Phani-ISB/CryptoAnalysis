# app_streamlit.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pyvis.network import Network
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import time

# ======================
# Load pre-trained models
# ======================
@st.cache_resource
def load_models():
    iso_model = joblib.load("isolation_forest.pkl")
    scaler = joblib.load("scaler.pkl")
    return iso_model, scaler

iso_model, scaler = load_models()

# ======================
# Load dataset
# ======================
st.title("Crypto Transaction Forensic Analysis")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success(f"✅ Dataset uploaded: {df.shape[0]} rows, {df.shape[1]} columns")
else:
    st.info("Please upload a CSV file to proceed.")
    st.stop()

# ======================
# Feature Engineering
# ======================
FEATURE_COLUMNS = [
    "ValueTransferred", "TransactionFee", "NumInputs", "NumOutputs",
    "BalanceBefore", "BalanceAfter", "AvgTxSize", "TimeDeltaFromPrevTx"
]

def prepare_features(df):
    df = df.copy()
    df['FeeRatio'] = df['TransactionFee'] / df['ValueTransferred'].replace(0, np.nan)
    df['LogValue'] = np.log1p(df['ValueTransferred'])
    df['InOutRatio'] = df['NumInputs'] / df['NumOutputs'].replace(0, 1)
    df['LargeTxFlag'] = (df['ValueTransferred'] > df['ValueTransferred'].quantile(0.99)).astype(int)
    df['ManyIO'] = ((df['NumInputs'] + df['NumOutputs']) > 6).astype(int)
    df.fillna(0, inplace=True)

    features = FEATURE_COLUMNS + ["FeeRatio", "LogValue", "InOutRatio", "LargeTxFlag", "ManyIO"]
    return df, df[features]

# ======================
# Tabs
# ======================
tab1, tab2 = st.tabs(["Scoring & Network", "Risk Dashboard"])

# ---------------------- Tab 1: Scoring + Network ----------------------
with tab1:
    st.header("Suspicious Transaction Scoring")

    if st.button("Compute Suspicious Scores"):
        progress_bar = st.progress(0)
        for i in range(0, 101, 10):
            time.sleep(0.1)
            progress_bar.progress(i)

        # Prepare features
        df_processed, X = prepare_features(df)
        try:
            X_scaled = scaler.transform(X)
        except ValueError as e:
            st.error(f"Feature mismatch: {e}")
            st.stop()

        # Isolation Forest anomaly scores
        if_scores = -iso_model.decision_function(X_scaled)
        if_scores = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min())

        # Convert to RiskScore (0–100)
        df_processed["RiskScore"] = (if_scores * 100).round(2)

        # Add RiskLevel
        def risk_level(score):
            if score > 80: return "High Risk"
            elif score > 50: return "Medium Risk"
            else: return "Low Risk"
        df_processed["RiskLevel"] = df_processed["RiskScore"].apply(risk_level)

        # Mark top 1% as suspicious
        threshold = np.percentile(df_processed["RiskScore"], 99)
        df_processed["Suspicious"] = (df_processed["RiskScore"] > threshold).astype(int)

        # Save in session for Risk Dashboard
        st.session_state["df_processed"] = df_processed
        st.success("✅ Scoring Complete — proceed to Risk Dashboard tab")

        # ---------------------- Show suspicious transactions ----------------------
        st.subheader("Suspicious Transactions")
        suspicious_df = (
            df_processed[df_processed["Suspicious"] == 1]
            .sort_values("RiskScore", ascending=False)  # <-- SORT FIX
        )
        st.dataframe(suspicious_df[[
            "TransactionID", "FromAddress", "ToAddress", "ValueTransferred",
            "RiskScore", "RiskLevel"
        ]])

        if not suspicious_df.empty:
            # Use TransactionID instead of index for stable selection
            txn_id = st.selectbox("Select Transaction ID", suspicious_df["TransactionID"])
            txn = suspicious_df[suspicious_df["TransactionID"] == txn_id].iloc[0]

            st.write("### Transaction Details")
            st.json(txn.to_dict())

            # Explainability: why flagged
            st.subheader("Explainability (Why Flagged)")
            reasons = []
            if txn["LargeTxFlag"] == 1: reasons.append("Unusually large transaction")
            if txn["ManyIO"] == 1: reasons.append("Many inputs/outputs (possible mixer/peel chain)")
            if txn["FeeRatio"] > 0.05: reasons.append("High fee relative to value")
            if txn["InOutRatio"] > 5: reasons.append("Unbalanced inputs vs outputs (layering risk)")
            if txn.get("AddressLabelFrom") == "darknet" or txn.get("AddressLabelTo") == "darknet":
                reasons.append("Linked to darknet address")
            if txn.get("AddressLabelFrom") == "mixer" or txn.get("AddressLabelTo") == "mixer":
                reasons.append("Linked to mixer")
            if not reasons:
                reasons.append("High anomaly score from Isolation Forest")
            st.write("- " + "\n- ".join(reasons))

        # ---------------------- Licit vs Suspicious Bar Chart ----------------------
        licit_count = len(df_processed) - suspicious_df.shape[0]
        illicit_count = suspicious_df.shape[0]
        fig_bar = go.Figure(data=[
            go.Bar(name="Licit", x=["Transactions"], y=[licit_count], marker_color="lightgreen"),
            go.Bar(name="Suspicious", x=["Transactions"], y=[illicit_count], marker_color="red")
        ])
        fig_bar.update_layout(title="Total Transactions: Licit vs Suspicious", barmode='stack')
        st.plotly_chart(fig_bar, use_container_width=True)

        # ---------------------- Network Graph for suspicious transactions ----------------------
        if not suspicious_df.empty:
            st.subheader("Suspicious Transaction Network")
            net = Network(height="600px", width="100%", notebook=False)
            for _, row in suspicious_df.iterrows():
                from_addr = row["FromAddress"]
                to_addr = row["ToAddress"]
                net.add_node(from_addr, label=from_addr, color="orange")
                net.add_node(to_addr, label=to_addr, color="red")
                net.add_edge(from_addr, to_addr)

            net.write_html("suspicious_network.html")
            st.components.v1.html(
                open("suspicious_network.html", "r", encoding="utf-8").read(),
                height=650
            )

# ---------------------- Tab 2: Wallet Risk Dashboard ----------------------
with tab2:
    st.header("Wallet Risk Dashboard")   # <-- NAME FIX

    if "df_processed" not in st.session_state:
        st.warning("⚠️ Please run scoring first in Tab 1 to enable Risk Dashboard.")
        st.stop()

    df_processed = st.session_state["df_processed"]
    suspicious_df = df_processed[df_processed["Suspicious"] == 1]

    # High-risk wallets: aggregate risk by address
    wallet_risk = (
        df_processed.groupby("FromAddress")
        .agg({"RiskScore": "mean", "Suspicious": "sum", "TransactionID": "count"})
        .rename(columns={
            "RiskScore": "WalletRiskScore",        # <-- RENAME
            "Suspicious": "SuspiciousCount",
            "TransactionID": "TotalTxns"
        })
    )
    wallet_risk["Wallet Risk Level"] = wallet_risk["WalletRiskScore"].apply(   # <-- RENAME
        lambda s: "High Risk" if s > 80 else ("Medium Risk" if s > 50 else "Low Risk")
    )
    top_wallets = wallet_risk.sort_values("WalletRiskScore", ascending=False).head(20)

    st.subheader("Top Risky Wallets")
    st.dataframe(top_wallets)

    # Bar chart for top wallets
    fig_wallets = px.bar(
        top_wallets.reset_index(),
        x="FromAddress",
        y="WalletRiskScore",
        color="Wallet Risk Level",
        title="Top 20 Risky Wallets (Avg Wallet Risk Score)"
    )
    st.plotly_chart(fig_wallets, use_container_width=True)
