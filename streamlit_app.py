"""Streamlit demo for the RiskLens decision service.

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
import requests
import streamlit as st

from src.config import load_config, resolve

TIMEOUT = 5


@st.cache_resource
def load_model():
    cfg = load_config()
    return joblib.load(resolve(cfg["paths"]["model"]))


@st.cache_data
def load_metrics() -> dict:
    cfg = load_config()
    return json.loads(resolve(cfg["paths"]["metrics"]).read_text())


def main() -> None:
    st.set_page_config(page_title="RiskLens decision service", page_icon="📞")
    st.title("Should we call this customer?")
    st.caption("Term deposit campaign. A missed subscriber costs 20 units of margin, "
               "a wasted call costs 1.")

    metrics = load_metrics()
    threshold = float(metrics["threshold"])
    st.write(f"Decision threshold: **{threshold:.2f}** (cost-based, chosen on out-of-fold "
             f"training predictions). Test PR-AUC **{metrics['test']['pr_auc']:.3f}** "
             f"against a {0.117:.1%} base rate.")

    mode = st.radio("Score with", ["the saved model (local)", "the FastAPI service"],
                    horizontal=True)

    with st.form("customer"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.slider("Age", 18, 95, 41)
            balance = st.number_input("Average yearly balance (EUR)", -8019, 102127, 1200)
            day = st.slider("Day of last contact", 1, 31, 12)
            campaign = st.slider("Contacts in this campaign", 1, 63, 2)
        with col2:
            pdays = st.slider("Days since previous contact (-1 = none)", -1, 871, -1)
            previous = st.slider("Contacts before this campaign", 0, 275, 0)
            job = st.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid",
                                       "management", "retired", "self-employed", "services",
                                       "student", "technician", "unemployed", "unknown"], index=4)
            month = st.selectbox("Month of last contact",
                                 ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
                                  "sep", "oct", "nov", "dec"], index=4)
        col3, col4 = st.columns(2)
        with col3:
            marital = st.selectbox("Marital status", ["divorced", "married", "single"], index=1)
            education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"], index=2)
            housing = st.selectbox("Housing loan", ["no", "yes"], index=1)
        with col4:
            loan = st.selectbox("Personal loan", ["no", "yes"])
            contact = st.selectbox("Contact type", ["cellular", "telephone", "unknown"])
            poutcome = st.selectbox("Previous campaign outcome", ["failure", "other", "success", "unknown"], index=3)
        default = st.selectbox("Credit in default", ["no", "yes"])
        submitted = st.form_submit_button("Score")

    if not submitted:
        return

    payload = {
        "age": age, "balance": balance, "day": day, "campaign": campaign,
        "pdays": pdays, "previous": previous, "job": job, "marital": marital,
        "education": education, "default": default, "housing": housing, "loan": loan,
        "contact": contact, "month": month, "poutcome": poutcome,
    }

    if mode.startswith("the saved"):
        model = load_model()
        cfg = load_config()
        columns = cfg["data"]["numeric"] + cfg["data"]["categorical"]
        probability = float(model.predict_proba(pd.DataFrame([payload])[columns])[0, 1])
    else:
        try:
            response = requests.post("http://localhost:8000/predict", json=payload,
                                     timeout=TIMEOUT)
        except requests.exceptions.RequestException:
            st.error("The service did not answer. Start it with "
                     "`uvicorn src.api:app --port 8000` and try again.")
            return
        if response.status_code == 422:
            st.error("The service rejected this input. Check the ranges in the form.")
            st.json(response.json())
            return
        if response.status_code != 200:
            st.error(f"The service answered {response.status_code}.")
            return
        probability = float(response.json()["probability"])

    decision = "contact" if probability >= threshold else "do not contact"
    left, right = st.columns(2)
    left.metric("Probability of subscribing", f"{probability:.1%}")
    right.metric("Recommended action", decision)
    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(f"The threshold is {threshold:.2f}. At the cost threshold the model "
               f"catches {metrics['test']['at_threshold']['recall']:.0%} of subscribers "
               f"while contacting {metrics['test']['at_threshold']['contact_rate']:.0%} "
               f"of customers; at 0.5 it catches "
               f"{metrics['test']['at_0.5']['recall']:.0%} while contacting "
               f"{metrics['test']['at_0.5']['contact_rate']:.0%}.")


if __name__ == "__main__":
    main()
