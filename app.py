import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder

# Load dataset to extract categorical options
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

with open("test_data.pkl", "rb") as f:
    test_data = pickle.load(f)
    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

# Categorical columns
categorical_cols = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
    'PaperlessBilling', 'PaymentMethod'
]

# Load encoder options
cat_values = {col: sorted(df[col].dropna().astype(str).unique().tolist()) for col in categorical_cols}
label_encoders = {col: LabelEncoder().fit(cat_values[col]) for col in categorical_cols}

# Load scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Feature order
feature_names = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
    'MonthlyCharges', 'TotalCharges'
]

# UI
st.title("📊 Customer Churn Prediction")
model_choice = st.selectbox("Select Prediction Model", [
    "KNN", "SVM", "Random Forest", "Logistic Regression",
    "Decision Tree", "AdaBoost", "Gradient Boosting", "Voting Classifier"
])

# Inputs
gender = st.selectbox("Gender", cat_values['gender'])
senior_citizen = st.selectbox("Senior Citizen", ['No', 'Yes'])
senior_citizen_val = 1 if senior_citizen == 'Yes' else 0
partner = st.selectbox("Partner", cat_values['Partner'])
dependents = st.selectbox("Dependents", cat_values['Dependents'])
tenure = st.slider("Tenure (months)", 0, 72, 12)
phone_service = st.selectbox("Phone Service", cat_values['PhoneService'])
multiple_lines = st.selectbox("Multiple Lines", cat_values['MultipleLines'])
internet_service = st.selectbox("Internet Service", cat_values['InternetService'])
online_security = st.selectbox("Online Security", cat_values['OnlineSecurity'])
online_backup = st.selectbox("Online Backup", cat_values['OnlineBackup'])
device_protection = st.selectbox("Device Protection", cat_values['DeviceProtection'])
tech_support = st.selectbox("Tech Support", cat_values['TechSupport'])
streaming_tv = st.selectbox("Streaming TV", cat_values['StreamingTV'])
streaming_movies = st.selectbox("Streaming Movies", cat_values['StreamingMovies'])
contract = st.selectbox("Contract", cat_values['Contract'])
paperless_billing = st.selectbox("Paperless Billing", cat_values['PaperlessBilling'])
payment_method = st.selectbox("Payment Method", cat_values['PaymentMethod'])
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0, step=0.1)
total_charges = st.number_input("Total Charges", min_value=0.0, value=2500.0, step=0.1)

# Transform input
encoded_inputs = [
    label_encoders['gender'].transform([gender])[0],
    senior_citizen_val,
    label_encoders['Partner'].transform([partner])[0],
    label_encoders['Dependents'].transform([dependents])[0],
    tenure,
    label_encoders['PhoneService'].transform([phone_service])[0],
    label_encoders['MultipleLines'].transform([multiple_lines])[0],
    label_encoders['InternetService'].transform([internet_service])[0],
    label_encoders['OnlineSecurity'].transform([online_security])[0],
    label_encoders['OnlineBackup'].transform([online_backup])[0],
    label_encoders['DeviceProtection'].transform([device_protection])[0],
    label_encoders['TechSupport'].transform([tech_support])[0],
    label_encoders['StreamingTV'].transform([streaming_tv])[0],
    label_encoders['StreamingMovies'].transform([streaming_movies])[0],
    label_encoders['Contract'].transform([contract])[0],
    label_encoders['PaperlessBilling'].transform([paperless_billing])[0],
    label_encoders['PaymentMethod'].transform([payment_method])[0],
    monthly_charges,
    total_charges
]

# Create input DataFrame
input_df = pd.DataFrame([encoded_inputs], columns=feature_names)
input_df[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(input_df[['tenure', 'MonthlyCharges', 'TotalCharges']])

# Model prediction
if st.button("Predict Churn"):
    model_path_map = {
        "KNN": "knn_model.pkl",
        "SVM": "svc_model.pkl",
        "Random Forest": "rf_model.pkl",
        "Logistic Regression": "lr_model.pkl",
        "Decision Tree": "dt_model.pkl",
        "AdaBoost": "ada_model.pkl",
        "Gradient Boosting": "gb_model.pkl",
        "Voting Classifier": "voting_model.pkl"
    }

    try:
        with open(model_path_map[model_choice], 'rb') as f:
            model = pickle.load(f)

        prediction = model.predict(input_df)
        accuracy = model.score(X_test, y_test)  # `X_test` and `y_test` must be available or preloaded

        if prediction[0] == 1:
            st.error(f"⚠️ The customer is likely to **CHURN**.\n\n🔍 Model: **{model_choice}**, Accuracy: **{accuracy:.2f}**")
        else:
            st.success(f"✅ The customer is **NOT** likely to churn.\n\n🔍 Model: **{model_choice}**, Accuracy: **{accuracy:.2f}**")

    except Exception as e:
        st.error(f"Error loading or using model: {e}")
