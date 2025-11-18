import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("breast_cancer_model.joblib")

st.title("🩺 Breast Cancer Prediction App")
st.write("This app predicts whether the tumor is **Benign (B)** or **Malignant (M)** using a trained ML model.")

# Sidebar inputs for features
st.sidebar.header("Input Features")

# Example input fields – adjust based on your dataset columns
# (Here I’m using 5 common numeric features — replace or add more from your dataset)
mean_radius = st.sidebar.number_input("Mean Radius", min_value=0.0, max_value=50.0, value=14.0)
mean_texture = st.sidebar.number_input("Mean Texture", min_value=0.0, max_value=50.0, value=19.0)
mean_perimeter = st.sidebar.number_input("Mean Perimeter", min_value=0.0, max_value=200.0, value=90.0)
mean_area = st.sidebar.number_input("Mean Area", min_value=0.0, max_value=2500.0, value=600.0)
mean_smoothness = st.sidebar.number_input("Mean Smoothness", min_value=0.0, max_value=1.0, value=0.1)

# Create dataframe for prediction
input_data = pd.DataFrame({
    'mean_radius': [mean_radius],
    'mean_texture': [mean_texture],
    'mean_perimeter': [mean_perimeter],
    'mean_area': [mean_area],
    'mean_smoothness': [mean_smoothness]
})

# Predict button
if st.button("Predict Diagnosis"):
    prediction = model.predict(input_data)[0]
    if prediction == 'M':
        st.error("🔴 The tumor is **Malignant** (Cancerous)")
    else:
        st.success("🟢 The tumor is **Benign** (Not Cancerous)")

# Footer
st.markdown("---")
st.caption("Developed by [Patel Sarju K.] | ML Model: Random Forest | Framework: Streamlit")
