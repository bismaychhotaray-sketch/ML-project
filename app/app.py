"""
Phase 6: Web Deployment (Flask App)
-----------------------------------
Student Name: Ayush Sinha | Roll No: 23052959
Objective: Serve the Neural Network via a web interface.
"""

import os
import numpy as np
import joblib
import tensorflow as tf
from flask import Flask, render_template, request

# Initialize Flask App
app = Flask(__name__)

# --- CONFIGURATION & LOADING ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR) # Go up one level

# Paths to models
MODEL_PATH = os.path.join(PROJECT_ROOT, "src", "project_data", "best_neural_network.keras")
DATA_PATH = os.path.join(PROJECT_ROOT, "src", "project_data", "processed_data.pkl")

print("Loading Models...")
# 1. Load Neural Network
model = tf.keras.models.load_model(MODEL_PATH)

# 2. Load the Scaler (Crucial: User input must be scaled just like training data)
data_payload = joblib.load(DATA_PATH)
scaler = data_payload['scaler']
print("✅ Models Loaded Successfully!")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = ""
    input_data = {}

    if request.method == 'POST':
        try:
            # 1. Get data from form
            # We need inputs in the specific order the model expects:
            # MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
            # Plus our ENGINEERED features: Rooms_per_Household, Bedrooms_per_Room, Population_per_Household
            
            # Extract raw inputs
            med_inc = float(request.form['MedInc'])
            house_age = float(request.form['HouseAge'])
            ave_rooms = float(request.form['AveRooms'])
            ave_bedrms = float(request.form['AveBedrms'])
            population = float(request.form['Population'])
            ave_occup = float(request.form['AveOccup'])
            latitude = float(request.form['Latitude'])
            longitude = float(request.form['Longitude'])

            # 2. Compute Unique Engineered Features (On the fly!)
            rooms_per_household = ave_rooms / ave_occup
            bedrooms_per_room = ave_bedrms / ave_rooms
            pop_per_household = population / ave_occup

            # 3. Create Array for Prediction (11 features total)
            features = np.array([[
                med_inc, house_age, ave_rooms, ave_bedrms, population, 
                ave_occup, latitude, longitude,
                rooms_per_household, bedrooms_per_room, pop_per_household
            ]])

            # 4. Scale Input
            features_scaled = scaler.transform(features)

            # 5. Predict (Output is in units of $100k)
            pred_value = model.predict(features_scaled)[0][0]
            price_formatted = f"${pred_value * 100000:,.2f}"

            prediction_text = f"Predicted House Value: {price_formatted}"
            
            # Keep input values to refill form
            input_data = request.form

        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template('index.html', prediction=prediction_text, inputs=input_data)

if __name__ == "__main__":
    app.run(debug=True, port=5000)