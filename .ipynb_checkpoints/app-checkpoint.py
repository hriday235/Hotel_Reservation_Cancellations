import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained pipeline
# The pipeline includes the preprocessor and the model
try:
    pipeline = joblib.load('hotel_cancellation_pipeline.pkl')
except FileNotFoundError:
    st.error(
        "Model file ('hotel_cancellation_pipeline.pkl') not found. "
        "Please run the `train_model.py` script first to train the model and generate the file."
    )
    st.stop()

# --- Streamlit App Interface ---

st.set_page_config(page_title="Hotel Booking Cancellation Predictor", layout="wide")

# Title and description
st.title("🏨 Hotel Booking Cancellation Predictor")
st.write(
    "Enter the details of a hotel booking to predict whether it will be canceled or not. "
    "The prediction is made using an XGBoost model trained on a hotel reservations dataset."
)

# --- Input Fields in the Sidebar ---
st.sidebar.header("Enter Booking Details")

def user_input_features():
    """
    Creates sidebar input widgets and returns a dictionary of user inputs.
    """
    no_of_adults = st.sidebar.number_input('Number of Adults', min_value=0, max_value=10, value=2)
    no_of_children = st.sidebar.number_input('Number of Children', min_value=0, max_value=10, value=0)
    no_of_weekend_nights = st.sidebar.number_input('Weekend Nights', min_value=0, max_value=14, value=1)
    no_of_week_nights = st.sidebar.number_input('Week Nights', min_value=0, max_value=30, value=2)
    
    type_of_meal_plan = st.sidebar.selectbox(
        'Meal Plan',
        ('Meal Plan 1', 'Meal Plan 2', 'Meal Plan 3', 'Not Selected')
    )
    
    required_car_parking_space = st.sidebar.selectbox('Requires Car Parking', (0, 1), format_func=lambda x: 'Yes' if x == 1 else 'No')
    
    room_type_reserved = st.sidebar.selectbox(
        'Room Type',
        ('Room_Type 1', 'Room_Type 2', 'Room_Type 3', 'Room_Type 4', 'Room_Type 5', 'Room_Type 6', 'Room_Type 7')
    )
    
    lead_time = st.sidebar.slider('Lead Time (days before arrival)', 0, 450, 85)
    
    arrival_year = st.sidebar.selectbox('Arrival Year', (2017, 2018))
    arrival_month = st.sidebar.slider('Arrival Month', 1, 12, 10)
    arrival_date = st.sidebar.slider('Arrival Date', 1, 31, 15)
    
    market_segment_type = st.sidebar.selectbox(
        'Market Segment',
        ('Online', 'Offline', 'Corporate', 'Complementary', 'Aviation')
    )
    
    repeated_guest = st.sidebar.selectbox('Repeated Guest', (0, 1), format_func=lambda x: 'Yes' if x == 1 else 'No')
    
    no_of_previous_cancellations = st.sidebar.number_input('Previous Cancellations', min_value=0, max_value=20, value=0)
    no_of_previous_bookings_not_canceled = st.sidebar.number_input('Previous Non-Canceled Bookings', min_value=0, max_value=60, value=0)
    
    avg_price_per_room = st.sidebar.number_input('Average Price per Room ($)', min_value=0.0, max_value=500.0, value=100.0, step=10.0, format="%.2f")
    no_of_special_requests = st.sidebar.number_input('Number of Special Requests', min_value=0, max_value=5, value=0)

    # Create a dictionary of the inputs
    data = {
        'no_of_adults': no_of_adults,
        'no_of_children': no_of_children,
        'no_of_weekend_nights': no_of_weekend_nights,
        'no_of_week_nights': no_of_week_nights,
        'type_of_meal_plan': type_of_meal_plan,
        'required_car_parking_space': required_car_parking_space,
        'room_type_reserved': room_type_reserved,
        'lead_time': lead_time,
        'arrival_year': arrival_year,
        'arrival_month': arrival_month,
        'arrival_date': arrival_date,
        'market_segment_type': market_segment_type,
        'repeated_guest': repeated_guest,
        'no_of_previous_cancellations': no_of_previous_cancellations,
        'no_of_previous_bookings_not_canceled': no_of_previous_bookings_not_canceled,
        'avg_price_per_room': avg_price_per_room,
        'no_of_special_requests': no_of_special_requests
    }
    return data

# Get user input
input_data = user_input_features()

# --- Main Panel for Prediction Display ---
st.subheader("Prediction")

# Display user inputs in a more organized way
st.write("Current Input Parameters:")
# Create two columns for displaying inputs
col1, col2 = st.columns(2)
# Split the dictionary of inputs for display
input_items = list(input_data.items())
mid_point = len(input_items) // 2

with col1:
    for key, value in input_items[:mid_point]:
        st.text(f"{key.replace('_', ' ').title()}: {value}")
with col2:
    for key, value in input_items[mid_point:]:
        st.text(f"{key.replace('_', ' ').title()}: {value}")


# Convert the dictionary to a DataFrame for prediction
# The column order must match the order during training
input_df = pd.DataFrame([input_data])

# Predict button
if st.sidebar.button('Predict Booking Status'):
    # Make prediction
    prediction_proba = pipeline.predict_proba(input_df)
    prediction = (prediction_proba[:, 1] >= 0.5).astype(int) # Using a 0.5 threshold

    st.subheader('Prediction Result')

    # Display the result with styling
    if prediction[0] == 1:
        st.error("Prediction: **Booking will be Canceled**", icon="🚨")
    else:
        st.success("Prediction: **Booking will NOT be Canceled**", icon="✅")

    # Display prediction probability
    st.write("Prediction Probability:")
    st.info(f"Probability of Cancellation: **{prediction_proba[0][1]*100:.2f}%**")
