## AI Usage Statement:
## AI was used to generate a template application and to test input methods.
## All code sections are heavily commented to show understanding of each section.

## Import statements and initial setup

from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re

st.set_page_config(
    page_title="Used Vehicle Price Predictor - ARTI 405 Final Project - Group 1 - Reduced Model",
    layout="centered"
)

## Customize application buttons

st.markdown(
    """
    <style>
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #003366;
        color: white;
        border: 1px solid #003366;
        font-weight: bold;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #004C99;
        color: white;
        border: 1px solid #004C99;
    }
    </style>
    """,
    unsafe_allow_html=True
)

## Load model and deployment bundle

# Identify the directory containing app.py
APP_DIR = Path(__file__).resolve().parent

try:

    model = joblib.load(
        APP_DIR / "final_project_model_ARTI_405.pkl"
    )

    deployment_bundle = joblib.load(
        APP_DIR / "deployment_bundle.pkl"
    )

    # Extract preprocessing components
    scaler = deployment_bundle["scaler"]
    feature_columns = deployment_bundle["feature_columns"]
    numerical_features = deployment_bundle["numerical_features"]

    model_loaded = True

except Exception as e:

    model_loaded = False

    st.error("Unable to load the model or deployment bundle.")
    st.error(f"Error details: {e}")

    st.stop()
    
## Confirm that the model has been loaded and hide once the user continues to the application

if not st.session_state.get("application_started", False):

    st.title("Used Vehicle Price Predictor - Reduced Model")
    st.subheader("ARTI 405 Final Project - Group 1")

    st.success("Model and preprocessing components loaded successfully.")

    st.write("**Model Type:**", type(model).__name__)
    st.write("**Columns Used:**", len(feature_columns))

    st.divider()


# Allow the user to continue after successful loading
if "application_started" not in st.session_state:
    st.session_state.application_started = False

if not st.session_state.application_started:

    st.write(
        "This project is designed as a demonstration of HCI principles and machine learning techniques. "
        "It can be used to predict the price of a vehicle based on user-provided information."
        " Please note: this is intended for educational purposes only and should not be used"
        " as a substitute for professional advice or services."
    )

    st.info(
        "Select Continue to begin entering vehicle information."
    )

    if st.button("Continue", use_container_width=True):
        st.session_state.application_started = True
        st.rerun()

    st.stop()


## Introduction to the application

st.title("Vehicle Information")

st.write(
    "Enter the requested information to receive an estimated "
    "value for the used vehicle."
)

st.divider()


## Vehicle information input form

with st.form("vehicle_information"):

    ## Basic Vehicle information

    st.subheader("Basic Vehicle Information")

    model_year = st.text_input(
        "Model Year",
        placeholder="Example: 2014"
    )

    mileage = st.text_input(
        "Mileage",
        placeholder="Example: 200000"
    )

    mpg = st.text_input(
        "Miles Per Gallon (MPG)",
        placeholder="Example: 30"
    )


    ## History of the Vehicle

    st.subheader("Vehicle History")

    accident_history = st.checkbox(
        "Vehicle has a history of accidents or damage"
    )

    one_owner = st.checkbox(
        "Vehicle has had only one previous owner"
    )


    ## Specifications of the Vehicle

    st.subheader("Vehicle Specifications")

    manufacturer = st.selectbox(
        "Manufacturer",
        [
            "Acura", "Audi", "BMW", "Buick", "Cadillac",
            "Chevrolet", "Chrysler", "Dodge", "Ford", "GMC",
            "Honda", "Hyundai", "Infiniti", "Jaguar", "Jeep",
            "Kia", "Land Rover", "Lexus", "Lincoln", "Mazda",
            "Mercedes-Benz", "Mitsubishi", "Nissan", "Porsche",
            "Ram", "Subaru", "Tesla", "Toyota", "Volkswagen",
            "Volvo"
        ]
    )

    engine_type = st.selectbox(
        "Engine Type",
        [
            "Electric",
            "Extra Large (4.0L+)",
            "Large (3.0L–3.9L)",
            "Medium (2.0L–2.9L)",
            "Small (<2.0L)",
            "Other"
        ]
    )

    transmission = st.selectbox(
        "Transmission",
        [
            "Automatic",
            "Manual",
            "CVT (Continuously Variable Transmission)",
            "Dual-Clutch",
            "Other/Unspecified"
        ]
    )

    drivetrain = st.selectbox(
        "Drivetrain",
        [
            "Four Wheel Drive",
            "All-Wheel Drive",
            "Front-Wheel Drive",
            "Rear-Wheel Drive",
            "Other/Unspecified"
        ]
    )

    fuel_type = st.selectbox(
        "Fuel Type",
        [
            "Gasoline",
            "Diesel",
            "E85 Flex Fuel",
            "Electric",
            "Hybrid",
            "Other"
        ]
    )


    ## Submission button

    st.divider()

    submitted = st.form_submit_button(
        "Predict Used Vehicle Price",
        use_container_width=True
    )


## Validate user inputs

if submitted:

    errors = []


    # Validate model year

    if not re.fullmatch(r"\d{4}", model_year.strip()):

        errors.append(
            "Model Year must contain exactly four digits."
        )

    elif int(model_year) <= 1900:

        errors.append(
            "Model Year must be later than 1900."
        )


    # Validate mileage

    if not re.fullmatch(r"\d+", mileage.strip()):

        errors.append(
            "Mileage must be a non-negative whole number."
        )


    # Validate MPG

    try:

        mpg_value = float(mpg)

        if not np.isfinite(mpg_value) or mpg_value < 0:

            errors.append(
                "MPG must be a valid non-negative number."
            )

    except ValueError:

        errors.append(
            "MPG must be a numerical value."
        )


    # Validate engine and fuel type compatibility

    if engine_type == "Electric" and fuel_type != "Electric":

        errors.append(
            "An electric-engine vehicle must use Electric as its fuel type."
        )


    # Remove previous prediction results when a new submission is made

    st.session_state.pop("prediction_result", None)
    st.session_state.pop("vehicle_summary", None)


    # Display validation errors

    if errors:

        st.error("Please correct the following errors:")

        for error in errors:
            st.write(f"- {error}")

    else:

        ## Prepare input features

        try:

            # Start with all 57 expected features set to zero
            input_data = pd.DataFrame(
                np.zeros((1, len(feature_columns))),
                columns=feature_columns
            )

            # Numeric features

            input_data["year"] = int(model_year)
            input_data["mileage"] = int(mileage)
            input_data["mpg"] = mpg_value

            input_data["accidents_or_damage"] = int(accident_history)
            input_data["one_owner"] = int(one_owner)


            # Categorical features

            # Translate dropdown selections into the exact feature names
            # used when training the model.

            manufacturer_mapping = {
                "Acura": "acura",
                "Audi": "audi",
                "BMW": "bmw",
                "Buick": "buick",
                "Cadillac": "cadillac",
                "Chevrolet": "chevrolet",
                "Chrysler": "chrysler",
                "Dodge": "dodge",
                "Ford": "ford",
                "GMC": "gmc",
                "Honda": "honda",
                "Hyundai": "hyundai",
                "Infiniti": "infiniti",
                "Jaguar": "jaguar",
                "Jeep": "jeep",
                "Kia": "kia",
                "Land Rover": "land rover",
                "Lexus": "lexus",
                "Lincoln": "lincoln",
                "Mazda": "mazda",
                "Mercedes-Benz": "mercedes-benz",
                "Mitsubishi": "mitsubishi",
                "Nissan": "nissan",
                "Porsche": "porsche",
                "Ram": "ram",
                "Subaru": "subaru",
                "Tesla": "tesla",
                "Toyota": "toyota",
                "Volkswagen": "volkswagen",
                "Volvo": "volvo"
            }

            engine_mapping = {
                "Electric": "Electric",
                "Extra Large (4.0L+)": "Extra Large (4.0L+)",
                "Large (3.0L–3.9L)": "Large (3.0L–3.9L)",
                "Medium (2.0L–2.9L)": "Medium (2.0L–2.9L)",
                "Small (<2.0L)": "Small (<2.0L)",
                "Other": "Other"
            }

            transmission_mapping = {
                "Automatic": "automatic",
                "Manual": "manual",
                "CVT (Continuously Variable Transmission)": "cvt",
                "Dual-Clutch": "dual-clutch",
                "Other/Unspecified": "other/unspecified"
            }

            drivetrain_mapping = {
                "Four Wheel Drive": "4wd",
                "All-Wheel Drive": "awd",
                "Front-Wheel Drive": "fwd",
                "Rear-Wheel Drive": "rwd",
                "Other/Unspecified": "other/unspecified"
            }

            fuel_mapping = {
                "Gasoline": "gasoline",
                "Diesel": "diesel",
                "E85 Flex Fuel": "e85 flex fuel",
                "Electric": "electric",
                "Hybrid": "hybrid",
                "Other": "other"
            }

            selected_categories = {
                "manufacturer": manufacturer_mapping[manufacturer],
                "engine": engine_mapping[engine_type],
                "transmission": transmission_mapping[transmission],
                "drivetrain": drivetrain_mapping[drivetrain],
                "fuel_type": fuel_mapping[fuel_type]
            }

            # Activate the selected category's flag
            for category, selection in selected_categories.items():

                feature_name = f"{category}_{selection}"

                if feature_name not in feature_columns:

                    raise ValueError(
                        f"Expected feature '{feature_name}' "
                        "was not found in the trained model."
                    )

                input_data[feature_name] = 1


            # Apply scaling based on deployment_bundle.pkl

            input_data[numerical_features] = scaler.transform(
                input_data[numerical_features]
            )


            # Generate prediction

            # Ensure the model receives the exact feature order
            input_data = input_data[feature_columns]

            prediction = model.predict(input_data)[0]

            # Store prediction so it remains visible after reruns
            st.session_state.prediction_result = float(prediction)

            st.session_state.vehicle_summary = {
                "Model Year": model_year,
                "Mileage": mileage,
                "MPG": mpg_value,
                "Accident/Damage History": "Yes" if accident_history else "No",
                "One-Owner Vehicle": "Yes" if one_owner else "No",
                "Manufacturer": manufacturer,
                "Engine Type": engine_type,
                "Transmission": transmission,
                "Drivetrain": drivetrain,
                "Fuel Type": fuel_type
            }

        except Exception as e:

            st.error("An error occurred while generating the prediction.")
            st.error(f"Error details: {e}")


## Display results for the prediction

if "prediction_result" in st.session_state:

    st.divider()

    st.subheader("Vehicle Price Prediction")

    prediction = st.session_state.prediction_result

    st.metric(
        label="Estimated Vehicle Value",
        value=f"${prediction:,.2f}"
    )

    st.success("Your vehicle price prediction was generated successfully.")

    st.subheader("Vehicle Information Summary")

    summary_df = pd.DataFrame(
        list(st.session_state.vehicle_summary.items()),
        columns=["Vehicle Attribute", "Selected Value"]
    )

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "This prediction is an estimate made based on a student made model."
        " Please note that it is not a guaranteed selling price or professional appraisal."
    )

    # Allow another prediction
    if st.button("Enter Another Vehicle", use_container_width=True):

        del st.session_state.prediction_result
        del st.session_state.vehicle_summary

        st.rerun()
