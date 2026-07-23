import streamlit as st
import pandas as pd
from src.predict import predict_price

st.set_page_config(
    page_title= "Flight Price Prediction", 
    page_icon = "✈️💵"
)

st.title("Flight Price Prediction Model")
st.write("Enter the flight details below to predict the ticket price.")

@st.cache_data
def load_data():
    return pd.read_csv("data/data.csv")

df = load_data()


airline = st.selectbox(
    "Airline",
    options= sorted(df["airline"].unique())
)
source_city= st.selectbox(
    "Source City",
    options= sorted(df["source_city"].unique())
)
departure_time= st.selectbox(
    "Departure Time",
    options= sorted(df["departure_time"].unique())
)
stops = st.selectbox(
    "Stops",
    options= sorted(df["stops"].unique())
)
arrival_time = st.selectbox(
    "Arrival Time",
    options= sorted(df["arrival_time"].unique())
)
destination_city = st.selectbox(
    "Destination City",
    options= sorted(df["destination_city"].unique())
)
airline_class = st.selectbox(
    "Class",
    options= sorted(df["class"].unique())
)
duration = st.number_input(
    "Duration (hours)", 
    min_value=float(df["duration"].min()),
    value=float(df["duration"].median())
)
days_left = st.number_input(
    "Days Left", 
    min_value=int(df["days_left"].min()),
    value=int(df["days_left"].median())
)
if st.button("Predict Ticket Price"):
    if source_city == destination_city:
        st.error("Source and Destination City cannot be the same.")
    else:
        input_df = pd.DataFrame({
            "airline": [airline],
            "source_city": [source_city],
            "departure_time": [departure_time],
            "stops": [stops],
            "arrival_time": [arrival_time],
            "destination_city": [destination_city],
            "class": [airline_class],
            "duration": [duration],
            "days_left": [days_left]
        })

        prediction = predict_price(input_df)

        st.success(f"Estimated Flight Price: ₹{prediction[0]:,.2f}")