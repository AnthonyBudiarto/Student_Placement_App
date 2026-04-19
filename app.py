import streamlit as st
import pandas as pd
import joblib

# Load model
clf_model = joblib.load("model_class.pkl")
reg_model = joblib.load("model_reg.pkl")

# Title
st.title("Student Placement Prediction App")

# Sidebar input
st.sidebar.header("Input Features")

def user_input():
    ssc = st.sidebar.slider("SSC Percentage", 0, 100, 70)
    hsc = st.sidebar.slider("HSC Percentage", 0, 100, 70)
    degree = st.sidebar.slider("Degree Percentage", 0, 100, 70)
    cgpa = st.sidebar.slider("CGPA", 0.0, 10.0, 7.0)

    entrance = st.sidebar.slider("Entrance Exam Score", 0, 100, 70)
    technical = st.sidebar.slider("Technical Skill Score", 0, 100, 70)
    soft = st.sidebar.slider("Soft Skill Score", 0, 100, 70)

    internship = st.sidebar.slider("Internship Count", 0, 10, 1)
    projects = st.sidebar.slider("Live Projects", 0, 10, 1)
    experience = st.sidebar.slider("Work Experience (months)", 0, 60, 6)

    certifications = st.sidebar.slider("Certifications", 0, 10, 1)
    attendance = st.sidebar.slider("Attendance Percentage", 0, 100, 80)
    backlogs = st.sidebar.slider("Backlogs", 0, 10, 0)

    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    extracurricular = st.sidebar.selectbox("Extracurricular Activities", ["Yes", "No"])

    data = {
        'ssc_percentage': ssc,
        'hsc_percentage': hsc,
        'degree_percentage': degree,
        'cgpa': cgpa,
        'entrance_exam_score': entrance,
        'technical_skill_score': technical,
        'soft_skill_score': soft,
        'internship_count': internship,
        'live_projects': projects,
        'work_experience_months': experience,
        'certifications': certifications,
        'attendance_percentage': attendance,
        'backlogs': backlogs,
        'gender': gender,
        'extracurricular_activities': extracurricular
    }

    return pd.DataFrame([data])

# Get input
input_df = user_input()

# Show input
st.subheader("User Input")
st.write(input_df)

# Prediction button
if st.button("Predict"):
    class_pred = clf_model.predict(input_df)[0]
    reg_pred = reg_model.predict(input_df)[0]

    st.subheader("Prediction Result")
    st.success("Prediction Completed!")

    st.write("Placement Status:", class_pred)
    st.metric("Estimated Salary (LPA)", round(reg_pred, 2))