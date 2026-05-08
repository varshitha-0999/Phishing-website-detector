# app.py
import streamlit as st
import pandas as pd
import joblib
import urllib.parse
import re

st.set_page_config(page_title="Phishing Website Detector", layout="centered")

MODEL_PATH = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"

# ─── Load model & scaler ────────────────────────────
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except FileNotFoundError:
    st.error("Model not found. Please run train_model.py first.")
    st.stop()

# ─── Simple real-time URL feature extractor ─────────
# (subset - adapt to your actual feature names)
def extract_url_features(url):
    features = {}

    # Parse
    parsed = urllib.parse.urlparse(url)
    domain = parsed.netloc.lower().replace("www.", "")
    path = parsed.path.lower()
    query = parsed.query.lower()

    # 1. Length of URL
    features["URL_Length"] = 1 if len(url) >= 54 else -1   # common threshold

    # 2. Has @ symbol
    features["having_At_Symbol"] = 1 if "@" in url else -1

    # 3. Double slash // not after protocol
    features["double_slash_redirecting"] = 1 if re.search(r'https?://.+//', url) else -1

    # 4. Prefix-Suffix (- in domain)
    features["Prefix_Suffix"] = 1 if "-" in domain.split(".")[0] else -1

    # 5. Sub-domain & multi-level
    subdomains = domain.split(".")
    features["having_Sub_Domain"] = 1 if len(subdomains) > 3 else -1

    # 6. HTTPS token in domain (suspicious)
    features["HTTPS_token"] = 1 if "https" in domain else -1

    # ... add 10–15 more features matching your dataset ...
    # For full real-time version you should implement all ~30 features

    # Fill missing with 0 or -1 (neutral)
    all_cols = [c for c in pd.read_csv("data/phishing_dataset.csv").columns if c != "Result"]
    row = []
    for col in all_cols:
        row.append(features.get(col, -1))   # default neutral

    return pd.DataFrame([row], columns=all_cols)

# ─── UI ─────────────────────────────────────────────
st.title("🛡️ Phishing Website Detector")
st.markdown("Enter a URL to check if it is **likely phishing** or **legitimate**.")

url = st.text_input("URL", placeholder="https://example.com/login", value="https://paypal-secure-login.com/update")

if st.button("Check URL", type="primary"):
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    with st.spinner("Analyzing..."):
        try:
            X_new = extract_url_features(url)
            X_new_scaled = scaler.transform(X_new)

            pred = model.predict(X_new_scaled)[0]
            proba = model.predict_proba(X_new_scaled)[0][1]  # prob phishing

            if pred == 1:
                st.error(f"⚠️ **PHISHING** (confidence: {proba:.1%})")
            else:
                st.success(f"✅ **Legitimate** (confidence: {(1-proba):.1%})")

            st.info("Note: This model uses URL features only. Always double-check suspicious sites!")

        except Exception as e:
            st.error(f"Error processing URL: {e}")

# Footer
st.markdown("---")
st.caption("Student project example — Phishing Website Detection (2025) • Random Forest / Logistic Regression")