import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Visa Approval App", layout="centered")

# ---------------- LOAD MODEL ----------------
model = joblib.load('xgb_final.pkl')
columns = joblib.load('columns.pkl')

# ---------------- TITLE ----------------
st.title("🌍 Visa Approval Prediction App")
st.markdown("### Check your visa approval chances instantly")

st.markdown("---")

# ---------------- INPUT SECTION ----------------
st.subheader("📋 Applicant Details")

col1, col2 = st.columns(2)

with col1:
    no_of_employees = st.number_input("👥 Number of Employees", min_value=0)
    prevailing_wage = st.number_input("💰 Prevailing Wage", min_value=0.0)
    company_age = st.number_input("🏢 Company Age (years)", min_value=0)

with col2:
    continent = st.selectbox("🌎 Continent",
                            ["Asia", "Europe", "North America", "Oceania", "South America"])

    education = st.selectbox("🎓 Education",
                             ["Doctorate", "High School", "Master's"])

    experience = st.selectbox("💼 Job Experience",
                              ["Yes", "No"])

# Additional inputs
training = st.selectbox("📚 Requires Job Training?", ["Yes", "No"])

region = st.selectbox("📍 Region of Employment",
                      ["Midwest", "Northeast", "South", "West"])

wage_unit = st.selectbox("📅 Wage Unit",
                         ["Month", "Week", "Year"])

full_time = st.selectbox("🕒 Full-Time Position?", ["Yes", "No"])

st.markdown("---")

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Visa Status"):

    # Create empty input
    input_dict = dict.fromkeys(columns, 0)

    # Fill numeric values
    input_dict['no_of_employees'] = no_of_employees
    input_dict['prevailing_wage'] = prevailing_wage
    input_dict['company_age'] = company_age

    # -------- ONE HOT ENCODING --------

    input_dict[f'continent_{continent}'] = 1
    input_dict[f"education_of_employee_{education}"] = 1

    if experience == "Yes":
        input_dict['has_job_experience_Y'] = 1

    if training == "Yes":
        input_dict['requires_job_training_Y'] = 1

    input_dict[f'region_of_employment_{region}'] = 1
    input_dict[f'unit_of_wage_{wage_unit}'] = 1

    if full_time == "Yes":
        input_dict['full_time_position_Y'] = 1

    # Convert to DataFrame
    input_df = pd.DataFrame([input_dict])

    # Prediction
    prediction = model.predict(input_df)[0]

    # -------- LABEL DECODING --------
    label_map = {
        0: "Rejected ❌",
        1: "Approved ✅"
    }

    result = label_map.get(prediction, prediction)

    # -------- OUTPUT UI --------
    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success(f"🎉 Visa Status: {result}")
        st.info("The applicant meets the criteria for visa approval.")
    else:
        st.error(f"⚠️ Visa Status: {result}")
        st.warning("The applicant may not meet eligibility criteria.")

    st.markdown("---")
    st.caption(" Powered by Machine Learning")