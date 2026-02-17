from flask import Flask, render_template, request
import numpy as np
import pickle
import pandas as pd

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

# Load column names
columns = pd.read_csv("cleaned_water_data.csv").drop(
    "Water_Consumed_Liters", axis=1
).columns

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    input_data = []

    for col in columns:
        input_data.append(float(request.form.get(col, 0)))

    prediction = model.predict([input_data])[0]

    return render_template(
        'index.html',
        prediction_text=f"Predicted Water Consumption: {round(prediction,2)} liters/day"
    )

if __name__ == "__main__":
    app.run(debug=True)
