from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("models/model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        area = float(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        age = int(request.form["age"])
        location = request.form["location"]
        property_type = request.form["property_type"]

        # Simple encoding assumption (model handles real encoding internally)
        features = np.array([[area, bedrooms, bathrooms, age, location, property_type]])

        prediction = model.predict(features)[0]

        return render_template("index.html", prediction_text=f"Predicted Price: ₹{prediction:.2f}")

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)