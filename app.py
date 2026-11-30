import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airline Satisfaction Predictor", layout="centered")
st.title("Airline Passenger Satisfaction Predictor")
st.write("Enter flight and service details to predict passenger satisfaction.")

@st.cache_resource
def load_model():
    return joblib.load("airline_satisfaction_classification_model.pkl")

model = load_model()

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    customer_type = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
    age = st.number_input("Age", min_value=1, max_value=110, value=34)
    travel_type = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])
    travel_class = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])
    flight_distance = st.number_input("Flight Distance", min_value=1, max_value=6000, value=1250)

with col2:
    dep_delay = st.number_input("Departure Delay in Minutes", min_value=0, max_value=2000, value=5)
    arr_delay = st.number_input("Arrival Delay in Minutes", min_value=0.0, max_value=2000.0, value=2.0)
    wifi = st.slider("Inflight wifi service", 0, 5, 4)
    time_conv = st.slider("Departure/Arrival time convenient", 0, 5, 4)
    booking = st.slider("Ease of Online booking", 0, 5, 4)
    gate = st.slider("Gate location", 0, 5, 3)

st.subheader("Onboard & Airport Service Ratings (0–5)")
c1, c2, c3 = st.columns(3)
with c1:
    food = st.slider("Food and drink", 0, 5, 4)
    boarding = st.slider("Online boarding", 0, 5, 5)
    seat = st.slider("Seat comfort", 0, 5, 4)
with c2:
    entertainment = st.slider("Inflight entertainment", 0, 5, 4)
    onboard = st.slider("On-board service", 0, 5, 5)
    legroom = st.slider("Leg room service", 0, 5, 4)
with c3:
    baggage = st.slider("Baggage handling", 0, 5, 4)
    checkin = st.slider("Checkin service", 0, 5, 4)
    cleanliness = st.slider("Cleanliness", 0, 5, 4)

if st.button("Predict Satisfaction"):
    input_df = pd.DataFrame({
        "Gender": [gender],
        "Customer Type": [customer_type],
        "Age": [age],
        "Type of Travel": [travel_type],
        "Class": [travel_class],
        "Flight Distance": [flight_distance],
        "Inflight wifi service": [wifi],
        "Departure/Arrival time convenient": [time_conv],
        "Ease of Online booking": [booking],
        "Gate location": [gate],
        "Food and drink": [food],
        "Online boarding": [boarding],
        "Seat comfort": [seat],
        "Inflight entertainment": [entertainment],
        "On-board service": [onboard],
        "Leg room service": [legroom],
        "Baggage handling": [baggage],
        "Checkin service": [checkin],
        "Cleanliness": [cleanliness],
        "Departure Delay in Minutes": [dep_delay],
        "Arrival Delay in Minutes": [arr_delay],
    })

    pred = bool(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])

    if pred:
        st.success(f"Prediction: **Satisfied** (Confidence: {prob * 100:.2f}%)")
    else:
        st.warning(f"Prediction: **Dissatisfied** (Satisfaction Probability: {prob * 100:.2f}%)")