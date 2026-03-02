import streamlit as st
import numpy as np
import joblib
from PIL import Image

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide"
)

# ---------------------------
# LOAD MODEL
# ---------------------------
@st.cache_resource
def load_model():
    model = joblib.load("best_random_forest_model.pkl")   # 👉 change to your model filename
    return model

model = load_model()

# ---------------------------
# HEADER
# ---------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: #ff4b4b;'>
    🍔 Food Delivery Time Prediction
    </h1>
    <p style='text-align: center; font-size:18px;'>
    Predict how long your food delivery will take 🚴‍♂️
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------------------
# INPUT SECTION
# ---------------------------
st.subheader("📍 Delivery Details")

col1, col2, col3 = st.columns(3)

with col1:
    distance = st.slider("Distance (km)", 0.5, 30.0, 5.0)

with col2:
    weather = st.selectbox(
        "Weather",
        ["Clear", "Rainy", "Foggy", "Stormy"]
    )

with col3:
    traffic = st.selectbox(
        "Traffic Level",
        ["Low", "Medium", "High"]
    )

col4, col5, col6 = st.columns(3)

with col4:
    vehicle = st.selectbox(
        "Vehicle Type",
        ["Bike", "Scooter", "Car"]
    )

with col5:
    time_of_day = st.selectbox(
        "Time of Day",
        ["Morning", "Afternoon", "Evening", "Night"]
    )

with col6:
    restaurant_prep = st.slider(
        "Restaurant Prep Time (min)",
        5, 60, 20
    )
    
col7, col8, col9 = st.columns(3)

with col7:
    courier_exp = st.slider(
        "Courier Experience (years)",
        0, 10, 2
    )


st.divider()

# ---------------------------
# ENCODING (MATCH TRAINING)
# ---------------------------
def encode_inputs(weather, traffic, vehicle, time_of_day):
    weather_map = {"Clear":0, "Rainy":1, "Foggy":2, "Stormy":3}
    traffic_map = {"Low":0, "Medium":1, "High":2}
    vehicle_map = {"Bike":0, "Scooter":1, "Car":2}
    time_map = {"Morning":0, "Afternoon":1, "Evening":2, "Night":3}
    
    return (
        weather_map[weather],
        traffic_map[traffic],
        time_map[time_of_day],
        vehicle_map[vehicle]
    )

# ---------------------------
# PREDICTION
# ---------------------------
st.subheader("⏱ Predict Delivery Time")

if st.button("🚀 Predict Time", use_container_width=True):

    w, t, tod, v = encode_inputs(weather, traffic, vehicle, time_of_day)

    features = np.array([[
        distance,        # Distance_km
        w,               # Weather
        t,               # Traffic_Level
        tod,             # Time_of_Day
        v,               # Vehicle_Type
        restaurant_prep, # Preparation_Time_min
        courier_exp      # Courier_Experience_yrs
    ]])

    prediction = model.predict(features)[0]

    st.success(f"🕒 Estimated Delivery Time: **{round(prediction,1)} minutes**")
    st.balloons()

# ---------------------------
# FOOTER
# ---------------------------
st.markdown("---")
st.markdown(
    "<center>Made with ❤️ using Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)