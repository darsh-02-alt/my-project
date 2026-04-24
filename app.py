import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# load model
model = pickle.load(open("dtr.pkl", "rb"))
preprocessor = pickle.load(open("preprocessor.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    
    year = int(request.form['Year'])
    rainfall = float(request.form['average_rain_fall_mm_per_year'])
    pesticides = float(request.form['pesticides_tonnes'])
    temp = float(request.form['avg_temp'])
    area = request.form['Area']
    crop = request.form['Item']

    data = [[year, rainfall, pesticides, temp, area, crop]]

    transformed = preprocessor.transform(data)

    prediction = model.predict(transformed)

    return render_template("index.html", prediction=prediction[0])

if __name__ == "__main__":
    app.run(debug=True)

