import streamlit as st
import numpy as np
import pickle
import shap
import pandas as pd
from fpdf import FPDF

# ---- Load trained model ----
model = pickle.load(open("model.pkl", "rb"))

# ---- Streamlit Page Config ----
st.set_page_config(page_title="Clinical Diabetes Risk Tool", layout="centered")

# ---- HEADER ----
st.title("🧬 Clinical Diabetes Risk Assessment Tool")
st.markdown("### 🏥 Primary Care Screening Interface")
st.info("⚠️ For screening use only. Not a diagnostic tool.")
st.markdown("---")

# ---- PATIENT INPUT SECTION ----
st.subheader("👩‍⚕️ Patient Clinical Data")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose (mg/dL)", 0.0)
    bp = st.number_input("Blood Pressure (mmHg)", 0.0)
    bmi = st.number_input("BMI (kg/m²)", 0.0)

with col2:
    dpf = st.number_input("Diabetes Pedigree Function", 0.0)
    age = st.number_input("Age (years)", 0, 120)

st.markdown("---")

# ---- PREDICTION & INTERPRETATION ----
if st.button("🔍 Assess Diabetes Risk"):

    input_data = np.array([[pregnancies, glucose, bp, bmi, dpf, age]])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Risk Assessment Result")

    # Color-coded risk and advice
    if probability > 0.7:
        st.error(f"⚠️ HIGH RISK: {probability*100:.1f}% probability")
        advice = (
            "Refer to physician immediately. Consider lifestyle modification, "
            "dietary counseling, and glucose monitoring (ADA 2023)."
        )
    elif probability > 0.3:
        st.warning(f"⚠️ MODERATE RISK: {probability*100:.1f}% probability")
        advice = (
            "Adopt healthy lifestyle: balanced diet, regular exercise, "
            "and periodic glucose checks (ADA 2023)."
        )
    else:
        st.success(f"✅ LOW RISK: {probability*100:.1f}% probability")
        advice = "Maintain healthy lifestyle; routine check-ups recommended."

    st.markdown("### 🧠 Clinical Interpretation")
    st.write(advice)

    # ---- SHAP EXPLANATION ----
    st.markdown("### 🔬 AI Explanation (Feature Contribution)")

    feature_names = ["Pregnancies","Glucose","BloodPressure","BMI","DPF","Age"]
    input_df = pd.DataFrame(input_data, columns=feature_names)

    explainer = shap.Explainer(model, input_df)
    shap_values = explainer(input_df)

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": shap_values.values[0]
    }).sort_values(by="Impact", key=abs, ascending=False)

    st.bar_chart(shap_df.set_index("Feature"))

    # ---- PDF REPORT ----
    if st.button("📄 Generate PDF Report"):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "Diabetes Risk Assessment Report", 0, 1, 'C')
        pdf.ln(10)
        pdf.set_font("Arial", "", 12)
        pdf.cell(0, 10, f"Predicted Risk: {probability*100:.1f}%", 0, 1)
        pdf.multi_cell(0, 10, f"Advice: {advice}")
        pdf.output("patient_report.pdf")
        st.success("✅ PDF report generated: patient_report.pdf")

# ---- FOOTER ----
st.markdown("---")
st.markdown("### 📚 Clinical Notes")
st.write("""
- Elevated glucose is the strongest predictor  
- High BMI correlates with insulin resistance  
- Increasing age raises baseline risk  
""")
