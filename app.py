
import streamlit as st
import pandas as pd
import joblib
import os


# Page configuration

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)


##########Load model

@st.cache_resource
def load_model():

    return joblib.load("models/best_model.pkl")


st.title("⚙️ AI Predictive Maintenance System")

st.write(
    "Machine Failure Risk Prediction using Machine Learning"
)


# Check model

if not os.path.exists("models/best_model.pkl"):

    st.error("Model not found! Run python -m src.train first.")
    st.stop()


bundle = load_model()
model = bundle["model"]


# Sidebar

st.sidebar.title("Machine Monitoring")

st.sidebar.write(
    "Enter machine sensor information below."
)

threshold = st.sidebar.slider(
    "Failure alert threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05
)


# Main dashboard

st.subheader("Machine Sensor Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=300.0
        )

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=400.0,
            value=310.0
        )

    with col2:

        speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=0,
            max_value=5000,
            value=1500
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=150.0,
            value=40.0
        )

        tool_wear = st.number_input(
            "Tool Wear (minutes)",
            min_value=0,
            max_value=300,
            value=100
        )

    submitted = st.form_submit_button(
        "Predict Machine Failure",
        use_container_width=True
    )


# Prediction

if submitted:

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    probability = model.predict_proba(
        input_data
    )[0][1]

    prediction = int(probability >= threshold)

    st.divider()

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Alert Threshold",
            f"{threshold * 100:.0f}%"
        )

    with col3:

        st.metric(
            "Selected Model",
            bundle["model_name"]
        )

    if prediction == 1:

        st.error(
            "⚠️ HIGH RISK: Potential machine failure detected!"
        )

        st.warning(
            "Recommend inspection by a qualified maintenance team."
        )

    else:

        st.success(
            "Machine classified as LOW RISK at the selected threshold."
        )

    st.progress(float(probability))

    st.write("### Sensor Details")

    st.dataframe(
        input_data,
        use_container_width=True
    )


# Model information

st.divider()

st.subheader("About this ML Model")

st.write(
    "This application uses a trained Scikit-learn classification "
    "pipeline to estimate machine failure probability."
)

st.caption(
    "Educational prototype. Predictions are not a guarantee "
    "of machine safety or actual future failure."
)
