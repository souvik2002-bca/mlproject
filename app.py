from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("model\product1.joblib")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    gender = int(request.form["gender"])
    age = int(request.form["age"])
    salary = int(request.form["salary"])

    features = np.array([[gender, age, salary]])
    prediction = model.predict(features)[0]

    result = "Customer Will Purchase" if prediction == 1 else "Customer Will NOT Purchase"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
    