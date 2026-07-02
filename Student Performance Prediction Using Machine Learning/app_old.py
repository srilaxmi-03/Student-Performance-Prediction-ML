import streamlit as st
import joblib
import pandas as pd
import numpy as np

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# -------------------------------
# Load Model
# -------------------------------

model = joblib.load("models/student_performance_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoders.pkl")

# -------------------------------
# Title
# -------------------------------

st.title("🎓 Student Performance Prediction System")

st.markdown("---")

st.write(
    "Enter the student details below to predict the **Exam Score**."
)

st.markdown("---")

# -------------------------------
# Numeric Inputs
# -------------------------------

hours = st.number_input(
    "Hours Studied",
    min_value=0,
    max_value=24,
    value=5
)

attendance = st.number_input(
    "Attendance (%)",
    min_value=0,
    max_value=100,
    value=80
)

sleep = st.number_input(
    "Sleep Hours",
    min_value=0,
    max_value=12,
    value=7
)

previous = st.number_input(
    "Previous Scores",
    min_value=0,
    max_value=100,
    value=75
)

tutoring = st.number_input(
    "Tutoring Sessions",
    min_value=0,
    max_value=20,
    value=2
)

physical = st.number_input(
    "Physical Activity",
    min_value=0,
    max_value=10,
    value=4
)

# -------------------------------
# Dropdowns
# -------------------------------

parental = st.selectbox(
    "Parental Involvement",
    ["Low","Medium","High"]
)

resources = st.selectbox(
    "Access to Resources",
    ["Low","Medium","High"]
)

activities = st.selectbox(
    "Extracurricular Activities",
    ["Yes","No"]
)

motivation = st.selectbox(
    "Motivation Level",
    ["Low","Medium","High"]
)

internet = st.selectbox(
    "Internet Access",
    ["Yes","No"]
)

income = st.selectbox(
    "Family Income",
    ["Low","Medium","High"]
)

teacher = st.selectbox(
    "Teacher Quality",
    ["Low","Medium","High"]
)

school = st.selectbox(
    "School Type",
    ["Public","Private"]
)

peer = st.selectbox(
    "Peer Influence",
    ["Positive","Neutral","Negative"]
)

learning = st.selectbox(
    "Learning Disabilities",
    ["Yes","No"]
)

education = st.selectbox(
    "Parental Education Level",
    ["High School","College","Postgraduate"]
)

distance = st.selectbox(
    "Distance from Home",
    ["Near","Moderate","Far"]
)

gender = st.selectbox(
    "Gender",
    ["Male","Female"]
)

st.markdown("---")
# -------------------------------
# Prediction
# -------------------------------

if st.button("🎯 Predict Exam Score"):

    try:

        input_data = pd.DataFrame([{
            "Hours_Studied": hours,
            "Attendance": attendance,
            "Parental_Involvement": parental,
            "Access_to_Resources": resources,
            "Extracurricular_Activities": activities,
            "Sleep_Hours": sleep,
            "Previous_Scores": previous,
            "Motivation_Level": motivation,
            "Internet_Access": internet,
            "Tutoring_Sessions": tutoring,
            "Family_Income": income,
            "Teacher_Quality": teacher,
            "School_Type": school,
            "Peer_Influence": peer,
            "Physical_Activity": physical,
            "Learning_Disabilities": learning,
            "Parental_Education_Level": education,
            "Distance_from_Home": distance,
            "Gender": gender
        }])

        # Encode categorical columns
        for column in encoders:
            input_data[column] = encoders[column].transform(input_data[column])

        # Scale the input
        input_scaled = scaler.transform(input_data)

        # Prediction
        prediction = model.predict(input_scaled)

        score = round(float(prediction[0]), 2)

        st.success(f"🎯 Predicted Exam Score : {score}")

        # Grade
        if score >= 90:
            grade = "A+ 🌟"
        elif score >= 80:
            grade = "A 🥳"
        elif score >= 70:
            grade = "B 👍"
        elif score >= 60:
            grade = "C 🙂"
        elif score >= 50:
            grade = "D 😐"
        else:
            grade = "F 😔"

        st.info(f"🏆 Grade : {grade}")

        progress = min(max(int(score), 0), 100)
        st.progress(progress)

        st.balloons()

    except Exception as e:
        st.error(f"Error: {e}")