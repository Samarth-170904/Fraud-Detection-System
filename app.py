from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form.to_dict()

        # Create full feature vector (30 features)
        features = [0] * 30

        # Real meaningful inputs
        features[0] = float(data["Time"])
        features[-1] = float(data["Amount"])

        # Simulated mapping for user-friendly fields
        features[1] = int(data["type"])
        features[2] = int(data["risk"])

        # Convert to numpy array
        features = np.array(features).reshape(1, -1)

        # Apply scaling
        features = scaler.transform(features)

        # Prediction
        probability = model.predict_proba(features)[0][1]

        prediction = 1 if probability > 0.3 else 0

        result = "🚨 Fraudulent Transaction" if prediction == 1 else "✅ Legitimate Transaction"

        return render_template("index.html",
                               prediction_text=f"{result} (Risk Score: {probability:.2f})")

    except Exception as e:
        return render_template("index.html",
                               prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)