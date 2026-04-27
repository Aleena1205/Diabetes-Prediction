import streamlit as st
import numpy as np
import pickle

# ------------------ CONFIG ------------------
st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🩺",
    layout="centered"
)

# ------------------ CUSTOM CSS ------------------
st.markdown("""
    <style>
    body {
        background-color: #fdf6f9;
    }
    .main {
        background-color: #fdf6f9;
    }
    h1 {
        color: #6c5ce7;
        text-align: center;
    }
    .stButton>button {
        background-color: #a29bfe;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }
    .stButton>button:hover {
        background-color: #6c5ce7;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ------------------ TITLE ------------------
st.title("🩺 Diabetes Prediction App")
st.markdown("### ✨ Enter Patient Details")
st.info("💡 Tip: Enter realistic medical values for accurate prediction")

# ------------------ INPUT LAYOUT ------------------
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.slider("Pregnancies", 0, 15, 1)
    glucose = st.slider("Glucose", 50, 200, 100)
    blood_pressure = st.slider("Blood Pressure", 40, 140, 70)
    skin_thickness = st.slider("Skin Thickness", 10, 100, 20)

with col2:
    insulin = st.slider("Insulin", 0, 300, 80)
    bmi = st.slider("BMI", 15.0, 50.0, 25.0)
    dpf = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.slider("Age", 10, 80, 25)

# ------------------ PREDICT ------------------
st.markdown("---")

if st.button("🔍 Predict Now"):

    errors = []

    # -------- VALIDATION --------
    if pregnancies > 10:
        st.warning("⚠️ High number of pregnancies — please confirm input")

    if glucose < 70:
        errors.append("Glucose is too low (invalid medical value)")
    if glucose > 200:
        errors.append("Glucose too high")

    if blood_pressure < 40 or blood_pressure > 140:
        errors.append("Blood Pressure out of range")

    if skin_thickness < 10:
        errors.append("Skin Thickness too low")

    if insulin < 15:
        errors.append("Insulin too low")
    if insulin > 300:
        errors.append("Insulin too high")

    if bmi < 15 or bmi > 50:
        errors.append("BMI out of range")

    if dpf < 0 or dpf > 2.5:
        errors.append("DPF out of range")

    if age < 10 or age > 90:
        errors.append("Age out of range")

    # -------- SHOW ERRORS --------
    if errors:
        for error in errors:
            st.warning(error)
        st.stop()

    # -------- PREDICTION --------
    input_data = np.array([[pregnancies, glucose, blood_pressure,
                            skin_thickness, insulin, bmi, dpf, age]])

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)

    st.markdown("## 🧾 Result")

    if prediction[0] == 1:
        st.error(f"⚠️ High Chance of Diabetes\n\nConfidence: {prob[0][1]*100:.2f}%")
    else:
        st.success(f"✅ Low Chance of Diabetes\n\nConfidence: {prob[0][0]*100:.2f}%")

# ------------------ FOOTER ------------------
st.markdown("---")
st.markdown(
    "<center>💜 Diabetes Prediction | Data Science Project</center>",
    unsafe_allow_html=True
)