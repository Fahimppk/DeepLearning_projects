import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(APP_DIR, "artifacts")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "fraud_ann.keras")
SCALER_PATH = os.path.join(ARTIFACT_DIR, "standard_scaler.pkl")
META_PATH = os.path.join(ARTIFACT_DIR, "feature_metadata.json")

st.set_page_config(page_title="FraudGuard | Transaction Intelligence", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
    .stApp { background: #f4f7fb; }
    [data-testid="stHeader"] { background: rgba(244,247,251,.92); }
    .main .block-container { padding-top: 1.7rem; max-width: 1400px; }
    .hero { background: linear-gradient(110deg,#10243e,#1c4268); padding: 1.55rem 1.8rem; border-radius: 16px; color: white; margin-bottom: 1.2rem; }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { color: #d8e5f2; margin: .4rem 0 0; }
    .metric-card { background: white; padding: 1rem 1.15rem; border: 1px solid #e5ebf2; border-radius: 12px; }
    .metric-label { color: #64748b; font-size: .85rem; }
    .metric-value { color: #10243e; font-size: 1.65rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: white; padding: 14px 16px; border: 1px solid #e5ebf2; border-radius: 12px; }
    .small-note { color: #64748b; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)

def ensure_dirs():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(os.path.join(APP_DIR, "data"), exist_ok=True)

def build_model(input_size):
    # Same ANN architecture and compile settings as the supplied notebook.
    model = keras.Sequential([
        keras.Input(shape=(input_size,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

def train_from_dataframe(raw_df):
    df = raw_df.copy()
    required = {"is_fraud", "transaction_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))
    if df["is_fraud"].isna().any():
        raise ValueError("The is_fraud target contains missing values.")
    target_values = set(pd.Series(df["is_fraud"]).dropna().unique().tolist())
    if not target_values.issubset({0, 1, False, True}):
        raise ValueError("is_fraud must contain binary values 0 and 1.")

    # Exact notebook preprocessing sequence:
    # categorical_columns from object dtype columns in original df;
    # drop is_fraud and transaction_id; get_dummies(drop_first=True, dtype=int);
    # bool columns converted to int; StandardScaler fit on training split only.
    categorical_columns = df.select_dtypes(include="object").columns
    x = df.drop(columns=["is_fraud", "transaction_id"])
    y = df["is_fraud"].astype(int)
    x = pd.get_dummies(
        x, columns=[c for c in categorical_columns if c in x.columns],
        drop_first=True, dtype=int
    )
    bool_columns = x.select_dtypes(include="bool").columns
    x[bool_columns] = x[bool_columns].astype(int)

    x_train, x_test, y_train, y_test = __import__(
        "sklearn.model_selection", fromlist=["train_test_split"]
    ).train_test_split(x, y, test_size=0.2, random_state=42)

    from sklearn.preprocessing import StandardScaler
    scaler_x = StandardScaler()
    x_train_scaled = scaler_x.fit_transform(x_train)
    x_test_scaled = scaler_x.transform(x_test)

    tf.keras.utils.set_random_seed(42)
    model = build_model(x_train_scaled.shape[1])
    history = model.fit(
        x_train_scaled, y_train, epochs=50, verbose=0,
        batch_size=32, validation_split=0.2
    )
    probabilities = model.predict(x_test_scaled, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    ensure_dirs()
    model.save(MODEL_PATH)
    joblib.dump(scaler_x, SCALER_PATH)
    metadata = {
        "feature_columns": list(x.columns),
        "categorical_columns": list(categorical_columns),
        "raw_columns": list(df.columns),
        "numeric_columns": list(df.drop(columns=["is_fraud", "transaction_id"]).select_dtypes(include=np.number).columns),
        "input_columns": list(df.drop(columns=["is_fraud", "transaction_id"]).columns),
        "class_names": {"0": "Legitimate", "1": "Fraud"},
        "threshold": 0.5,
        "training_rows": int(len(df)),
        "test_rows": int(len(x_test)),
        "accuracy": float((predictions == y_test.to_numpy()).mean()),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "epochs": 50,
        "batch_size": 32
    }
    # Keep dropdown choices for categorical raw columns.
    metadata["categorical_options"] = {
        col: df[col].dropna().astype(str).unique().tolist()
        for col in metadata["categorical_columns"] if col in metadata["input_columns"]
    }
    metadata["categorical_levels"] = {
        col: df[col].dropna().astype(str).unique().tolist()
        for col in metadata["categorical_columns"] if col in metadata["input_columns"]
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata, history

@st.cache_resource
def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(META_PATH)):
        return None
    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(META_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    return model, scaler, metadata

def preprocess_one_record(record, metadata):
    # Reproduce pd.get_dummies(drop_first=True) and enforce training feature order.
    row = pd.DataFrame([record])
    categorical = [c for c in metadata["categorical_columns"] if c in row.columns]
    # Preserve the category ordering from training so drop_first uses the same
    # reference category as the notebook's full-data get_dummies operation.
    for col in categorical:
        levels = metadata.get("categorical_levels", {}).get(col, [])
        row[col] = pd.Categorical(row[col].astype(str), categories=levels)
    row_encoded = pd.get_dummies(row, columns=categorical, drop_first=True, dtype=int)
    bool_columns = row_encoded.select_dtypes(include="bool").columns
    row_encoded[bool_columns] = row_encoded[bool_columns].astype(int)
    row_encoded = row_encoded.reindex(columns=metadata["feature_columns"], fill_value=0)
    return row_encoded

def add_prediction(record, probability, prediction):
    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Amount (USD)": float(record.get("amount_usd", 0)),
        "Result": "Fraud" if prediction else "Legitimate",
        "Fraud probability": f"{probability:.2%}"
    })
    st.session_state.history = st.session_state.history[:100]

st.markdown("""
<div class="hero">
  <h1>🛡️ FraudGuard</h1>
  <p>Credit card transaction intelligence · Local machine learning workspace</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Workspace")
    st.caption("Runs locally on this computer. No hosting or cloud API is used.")
    uploaded = st.file_uploader("Upload training CSV", type=["csv"], help="Use the same credit_card_fraud_2026.csv dataset used in your notebook.")
    if uploaded is not None:
        st.session_state["uploaded_bytes"] = uploaded.getvalue()
        st.session_state["uploaded_name"] = uploaded.name
    train_clicked = st.button("Train / refresh model", type="primary", use_container_width=True,
                              disabled=("uploaded_bytes" not in st.session_state))
    if train_clicked:
        training_df = pd.read_csv(pd.io.common.BytesIO(st.session_state["uploaded_bytes"]))
        with st.spinner("Training ANN using the notebook's preprocessing and settings..."):
            meta, _ = train_from_dataframe(training_df)
            st.cache_resource.clear()
            st.success(f"Model trained. Test accuracy: {meta['accuracy']:.2%}")
    st.divider()
    st.markdown("**Model status**")
    if os.path.exists(MODEL_PATH):
        st.success("Model files found")
    else:
        st.warning("Model not trained yet")
    st.caption("Upload your CSV and train once. Model files are saved in the local artifacts/ folder.")

artifacts = load_artifacts()
if artifacts is None:
    st.info("To get started, upload your training CSV in the sidebar and click **Train / refresh model**.")
    st.markdown("### Expected dataset columns")
    st.write("Your notebook expects an `is_fraud` target column and a `transaction_id` column. The other columns become model inputs.")
    st.stop()

model, scaler, metadata = artifacts

# Re-read uploaded dataset for dataset-level dashboard metrics, when available.
dashboard_df = None
if "uploaded_bytes" in st.session_state:
    dashboard_df = pd.read_csv(pd.io.common.BytesIO(st.session_state["uploaded_bytes"]))
else:
    saved_csv = os.path.join(APP_DIR, "data", "credit_card_fraud_2026.csv")
    if os.path.exists(saved_csv):
        dashboard_df = pd.read_csv(saved_csv)

tab_dashboard, tab_predict, tab_history, tab_about = st.tabs(
    ["Overview", "Fraud prediction", "Prediction history", "Model details"]
)

with tab_dashboard:
    st.subheader("Transaction overview")
    if dashboard_df is not None and "is_fraud" in dashboard_df.columns:
        total = len(dashboard_df)
        fraud_count = int((dashboard_df["is_fraud"] == 1).sum())
        legitimate_count = total - fraud_count
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total transactions", f"{total:,}")
        c2.metric("Fraud transactions", f"{fraud_count:,}")
        c3.metric("Legitimate", f"{legitimate_count:,}")
        c4.metric("Fraud rate", f"{(fraud_count / total * 100) if total else 0:.2f}%")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Transaction class distribution")
            counts = dashboard_df["is_fraud"].value_counts().rename(index={0: "Legitimate", 1: "Fraud"})
            st.bar_chart(counts)
        with right:
            st.markdown("#### Transaction amount distribution")
            if "amount_usd" in dashboard_df.columns:
                st.line_chart(dashboard_df["amount_usd"].dropna().reset_index(drop=True))
            else:
                st.info("No amount_usd column found in this dataset.")
        if "merchant_category" in dashboard_df.columns:
            st.markdown("#### Fraud by merchant category")
            category_stats = dashboard_df.groupby("merchant_category")["is_fraud"].agg(["count", "sum"]).rename(
                columns={"count": "Transactions", "sum": "Fraud cases"}
            )
            st.bar_chart(category_stats)
    else:
        st.info("Upload the original CSV in the sidebar to display dataset-level overview metrics.")
    st.markdown("#### Recent predictions")
    recent = st.session_state.get("history", [])
    if recent:
        st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)
    else:
        st.caption("No predictions made in this session yet.")

with tab_predict:
    st.subheader("Analyze a transaction")
    st.write("Enter the transaction attributes. The app applies the saved training scaler and the same dummy-column layout used by your notebook.")
    input_columns = metadata["input_columns"]
    categorical_columns = [c for c in metadata["categorical_columns"] if c in input_columns]
    numeric_columns = [c for c in input_columns if c not in categorical_columns]
    record = {}
    left, right = st.columns(2)
    for i, col in enumerate(numeric_columns):
        with (left if i % 2 == 0 else right):
            if col == "amount_usd":
                record[col] = st.number_input(col, min_value=0.0, value=100.0, step=1.0, format="%.2f")
            else:
                record[col] = st.number_input(col, value=0.0, step=1.0, format="%.4f")
    if categorical_columns:
        st.markdown("#### Categorical transaction details")
        cols = st.columns(2)
        for i, col in enumerate(categorical_columns):
            options = metadata.get("categorical_options", {}).get(col, [])
            with cols[i % 2]:
                if options:
                    record[col] = st.selectbox(col, options=options)
                else:
                    record[col] = st.text_input(col)
    if st.button("Run fraud analysis", type="primary", use_container_width=True):
        encoded = preprocess_one_record(record, metadata)
        scaled = scaler.transform(encoded)
        probability = float(model.predict(scaled, verbose=0)[0][0])
        prediction = int(probability >= metadata.get("threshold", 0.5))
        add_prediction(record, probability, prediction)
        st.session_state["last_result"] = (probability, prediction)
    if "last_result" in st.session_state:
        probability, prediction = st.session_state["last_result"]
        st.divider()
        if prediction == 1:
            st.error("⚠️ Potential fraudulent transaction")
        else:
            st.success("✓ Transaction classified as legitimate")
        st.metric("Fraud probability", f"{probability:.2%}")
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption("Decision threshold: 0.50. This is a model prediction, not a guarantee or a bank decision.")

with tab_history:
    st.subheader("Prediction history")
    history = st.session_state.get("history", [])
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        csv_data = pd.DataFrame(history).to_csv(index=False).encode("utf-8")
        st.download_button("Download prediction history (CSV)", csv_data, "fraud_prediction_history.csv", "text/csv")
    else:
        st.info("Prediction history will appear here after you analyze transactions.")

with tab_about:
    st.subheader("Model information")
    a, b, c = st.columns(3)
    a.metric("ANN layers", "64 → 32 → 1")
    b.metric("Decision threshold", "0.50")
    c.metric("Test accuracy", f"{metadata['accuracy']:.2%}")
    st.write({
        "Architecture": "Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid)",
        "Optimizer": "Adam, learning_rate=0.001",
        "Loss": "binary_crossentropy",
        "Training": f"{metadata['epochs']} epochs, batch_size={metadata['batch_size']}",
        "Train/test split": "80/20, random_state=42",
        "Preprocessing": "pd.get_dummies(drop_first=True, dtype=int), bool-to-int, StandardScaler",
        "Trained at": metadata["trained_at"],
        "Feature count": len(metadata["feature_columns"])
    })
    st.caption("The model is intended for educational demonstration. Validate it carefully before any real financial use.")
