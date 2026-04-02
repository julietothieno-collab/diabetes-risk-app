import streamlit as st
import numpy as np
import pickle
import shap
import pandas as pd

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Clinical Diabetes Risk Tool", layout="centered")

# ---- HEADER ----
st.title("🩺 Clinical Diabetes Risk Assessment Tool")
st.markdown("### 🏥 Primary Care Screening Interface")
st.info("⚠️ For screening use only. Not a diagnostic tool.")

st.markdown("---")

# ---- PATIENT INPUT SECTION ----
st.subheader("👤 Patient Clinical Data")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose (mg/dL)", 0.0)
    bp = st.number_input("Blood Pressure (mmHg)", 0.0)
    skin = st.number_input("Skin Thickness (mm)", 0.0)

with col2:
    insulin = st.number_input("Insulin (mu U/ml)", 0.0)
    bmi = st.number_input("BMI (kg/m²)", 0.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0)
    age = st.number_input("Age (years)", 0, 120)

st.markdown("---")

# ---- PREDICTION ----
if st.button("🔍 Assess Diabetes Risk"):
    
    input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Risk Assessment Result")

    if probability > 0.3:
        st.error(f"⚠️ HIGH RISK: {probability*100:.1f}% probability")
    else:
        st.success(f"✅ LOW RISK: {probability*100:.1f}% probability")

    st.markdown("### 🧠 Clinical Interpretation")
    st.write("Risk estimation based on metabolic indicators. Recommend further evaluation if high risk.")

    # ---- SHAP EXPLANATION ----
    st.markdown("### 🔬 AI Explanation (Feature Contribution)")

    feature_names = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DPF","Age"]
    input_df = pd.DataFrame(input_data, columns=feature_names)

    explainer = shap.Explainer(model, input_df)
    shap_values = explainer(input_df)

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": shap_values.values[0]
    }).sort_values(by="Impact", key=abs, ascending=False)

    st.bar_chart(shap_df.set_index("Feature"))

# ---- FOOTER ----
st.markdown("---")
st.markdown("### 📚 Clinical Notes")
st.write("""
- Elevated glucose is the strongest predictor  
- High BMI correlates with insulin resistance  
- Increasing age raises baseline risk  
""")
