import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/titanic_model.pkl")

st.title("🚢 Titanic Survival Predictor")

# User input
age = st.number_input("Age", 1, 100, 25)
fare = st.number_input("Fare", 0.0, 600.0, 50.0)
sex = st.selectbox("Sex", ["Male", "Female"])
pclass = st.selectbox("Passenger Class", [1,2,3])
sibsp = st.number_input("Siblings/Spouses aboard", 0, 8, 0)
parch = st.number_input("Parents/Children aboard", 0, 6, 0)
embarked = st.selectbox("Port of Embarkation", [0,1,2])

# Convert input
sex_val = 1 if sex=="Female" else 0
X_new = pd.DataFrame([[age, fare, sex_val, sibsp, parch, pclass, embarked]],
                     columns=["Age","Fare","Sex","sibsp","Parch","Pclass","Embarked"])

# Predict
if st.button("Predict Survival"):
    pred = model.predict(X_new)[0]
    st.success("✅ Survived" if pred==1 else "❌ Did Not Survive")
