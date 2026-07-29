import streamlit as st
import pandas as pd
import pickle

df = pd.read_csv("Salary Data.csv")


with open("salary_model.pkl", "rb") as file:
    model = pickle.load(file)

job_titles = sorted(df["Job Title"].dropna().unique())

st.set_page_config(

    page_title="Employee Salary Predictor",

    page_icon="💼",

    layout="wide"

)

st.title("💼 Employee Salary Prediction")

st.caption(
    "Predict annual salary using Machine Learning"
)

st.divider()

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("👤 Employee Details")

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=70,
        value=25
    )

    gender = st.selectbox(
        "Gender",
        ["Male","Female"]
    )

    education = st.selectbox(
        "Education Level",
        ["Bachelor's","Master's","PhD"]
    )

    experience = st.number_input(
        "Years of Experience",
        min_value=0.0,
        max_value=40.0,
        value=2.0
    )

    job_title = st.selectbox(
        "Job Title",
        job_titles
    )
with col2:

    st.subheader("ℹ Model Info")

    st.info("""
**Model**

Random Forest Regressor

**Dataset**

375 Employees

**Features**

5

**Prediction**

Annual Salary
""")

if st.button("💰 Predict Salary"):

    input_data = pd.DataFrame({

        "Age":[age],
        "Gender":[gender],
        "Education Level":[education],
        "Job Title":[job_title],
        "Years of Experience":[experience]

    })

    prediction = model.predict(input_data)

    st.divider()

    st.success("Prediction Successful ✅")

    st.metric(

        label="Estimated Annual Salary",

        value=f"₹ {prediction[0]:,.0f}"

    )
with st.sidebar:

    st.title("💼 Salary Predictor")

    st.write("---")

    st.write("### Machine Learning")

    st.write("✔ Random Forest")

    st.write("### Dataset")

    st.write("375 Employee Records")

    st.write("### Developed By")

    st.write("Khyathi Jagan")