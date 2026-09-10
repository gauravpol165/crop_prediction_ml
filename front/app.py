import os
import pandas as pd
from flask import Flask, request, render_template, redirect, url_for
import joblib

# Create Flask app
flask_app = Flask(__name__)

# Get the folder where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load improved model
model_path = os.path.join(BASE_DIR, "model_improved.pkl")
model = joblib.load(model_path)


@flask_app.route("/")
def Home():
    return render_template("index.html")


@flask_app.route("/predict", methods=["POST"])
def predict():

    # Keep user's entered values
    form_data = {
        "Nitrogen": request.form.get("Nitrogen", ""),
        "Phosphorus": request.form.get("Phosphorus", ""),
        "Potassium": request.form.get("Potassium", ""),
        "temperature": request.form.get("temperature", ""),
        "humidity": request.form.get("humidity", ""),
        "ph": request.form.get("ph", ""),
        "rainfall": request.form.get("rainfall", "")
    }

    try:
        # Convert values to float
        nitrogen = float(form_data["Nitrogen"])
        phosphorus = float(form_data["Phosphorus"])
        potassium = float(form_data["Potassium"])
        temperature = float(form_data["temperature"])
        humidity = float(form_data["humidity"])
        ph = float(form_data["ph"])
        rainfall = float(form_data["rainfall"])

        # Allowed ranges
        ranges = {
            "Nitrogen": (0, 140),
            "Phosphorus": (5, 145),
            "Potassium": (5, 205),
            "temperature": (0, 50),
            "humidity": (0, 100),
            "ph": (1, 14),
            "rainfall": (0, 300)
        }

        values = {
            "Nitrogen": nitrogen,
            "Phosphorus": phosphorus,
            "Potassium": potassium,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall
        }

        # Validate ranges
        for field, value in values.items():
            minimum, maximum = ranges[field]

            if value < minimum or value > maximum:
                return render_template(
                    "index.html",
                    error_message=(
                        f"Invalid {field}. "
                        f"Please enter a value between "
                        f"{minimum} and {maximum}."
                    ),
                    form_data=form_data
                )

        # Create DataFrame with the same feature names used during training
        features = pd.DataFrame([{
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall
        }])

        # Predict crop
        prediction = model.predict(features)

        # Prediction probabilities
        probabilities = model.predict_proba(features)

        predicted_crop = prediction[0]
        predicted_probability = max(probabilities[0]) * 100

        # Crop image
        crop_image = f"crops/{predicted_crop.lower()}.png"

        return render_template(
            "index.html",
            prediction_text=predicted_crop,
            probability=round(predicted_probability, 2),
            crop_image=crop_image,
            form_data=form_data
        )

    except ValueError:
        return render_template(
            "index.html",
            error_message="Please enter valid numeric values in all fields.",
            form_data=form_data
        )


@flask_app.route("/new")
def new_prediction():
    return redirect(url_for("Home"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    flask_app.run(host="0.0.0.0", port=port, debug=False)