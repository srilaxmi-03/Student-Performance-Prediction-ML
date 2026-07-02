import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------
# LOAD MODEL
# -----------------------------

model = joblib.load("models/student_performance_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoders.pkl")

# -----------------------------
# CUSTOM CSS
# -----------------------------

st.markdown("""
<style>

.main{
background:#f7f9fc;
}

h1{
text-align:center;
color:#1565C0;
}

.big-font{
font-size:20px;
font-weight:bold;
color:#1565C0;
}

.result{
padding:20px;
border-radius:10px;
background:#E3F2FD;
text-align:center;
font-size:25px;
font-weight:bold;
}

</style>
""",unsafe_allow_html=True)

# -----------------------------
# TITLE
# -----------------------------

st.title("🎓 Student Performance Prediction System")

st.write("Predict a student's exam score using Machine Learning.")

st.markdown("---")

# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.title("About")

st.sidebar.info("""
This project predicts a student's exam score based on:

✔ Study Hours

✔ Attendance

✔ Sleep Hours

✔ Motivation

✔ Family Background

✔ Teacher Quality

✔ Internet Access

✔ Physical Activity
""")

st.sidebar.success("Machine Learning Project")

# -----------------------------
# INPUTS
# -----------------------------

col1,col2=st.columns(2)

with col1:

    hours=st.slider("Hours Studied",0,24,5)

    attendance=st.slider("Attendance",0,100,80)

    sleep=st.slider("Sleep Hours",0,12,7)

    previous=st.slider("Previous Score",0,100,75)

    tutoring=st.slider("Tutoring Sessions",0,20,2)

    physical=st.slider("Physical Activity",0,10,4)

with col2:

    parental=st.selectbox("Parental Involvement",["Low","Medium","High"])

    resources=st.selectbox("Access to Resources",["Low","Medium","High"])

    activities=st.selectbox("Extracurricular Activities",["Yes","No"])

    motivation=st.selectbox("Motivation Level",["Low","Medium","High"])

    internet=st.selectbox("Internet Access",["Yes","No"])

    income=st.selectbox("Family Income",["Low","Medium","High"])

    teacher=st.selectbox("Teacher Quality",["Low","Medium","High"])

    school=st.selectbox("School Type",["Public","Private"])

    peer=st.selectbox("Peer Influence",["Positive","Neutral","Negative"])

    learning=st.selectbox("Learning Disabilities",["Yes","No"])

    education=st.selectbox("Parental Education Level",
    ["High School","College","Postgraduate"])

    distance=st.selectbox("Distance From Home",
    ["Near","Moderate","Far"])

    gender=st.selectbox("Gender",
    ["Male","Female"])
    st.markdown("---")

# -----------------------------
# PREDICT BUTTON
# -----------------------------

if st.button("🎯 Predict Exam Score", use_container_width=True):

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

    # Encode categorical values
    for col in encoders:
        input_data[col] = encoders[col].transform(input_data[col])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    score = round(float(prediction[0]), 2)

    st.markdown("## 📊 Prediction Result")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("🎯 Predicted Score", score)

    if score >= 90:
        grade = "A+ 🌟"
        message = "Outstanding Performance!"
    elif score >= 80:
        grade = "A 🏆"
        message = "Excellent Work!"
    elif score >= 70:
        grade = "B 👍"
        message = "Very Good!"
    elif score >= 60:
        grade = "C 🙂"
        message = "Good. Keep Improving!"
    elif score >= 50:
        grade = "D 😐"
        message = "Needs More Practice."
    else:
        grade = "F ❌"
        message = "Needs Significant Improvement."

    with c2:
        st.metric("🏆 Grade", grade)

    with c3:
        st.metric("📈 Performance", f"{score}%")

    st.progress(min(int(score), 100))

    st.success(message)

    st.balloons()

    st.markdown("---")

    st.subheader("📋 Student Input Summary")

    st.dataframe(input_data)

    csv = input_data.copy()
    csv["Predicted_Exam_Score"] = score
    csv["Grade"] = grade

    csv_data = csv.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction Report",
        data=csv_data,
        file_name="prediction_report.csv",
        mime="text/csv"
    )