from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from flask import render_template




app = Flask(__name__)

# ✅ Allow all origins for CORS (fix for browser fetch error)
CORS(app, resources={r"/*": {"origins": "*"}})

# ✅ Load trained model
try:
    model = joblib.load('risk_model.pkl')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        print("📩 Received data:", data)

        if not data:
            return jsonify({'error': 'No input data received'}), 400

        # ✅ Validate fields
        required_fields = ['age', 'bp', 'sugar', 'weight', 'hemoglobin']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400

        # ✅ Convert input safely
        try:
            features = pd.DataFrame([{
                'age': float(data['age']),
                'bp': float(data['bp']),
                'sugar': float(data['sugar']),
                'weight': float(data['weight']),
                'hemoglobin': float(data['hemoglobin'])
            }])
        except ValueError:
            return jsonify({'error': 'All fields must be numeric'}), 400

        # ✅ Make prediction
        prediction = model.predict(features)[0]
        risk = "High" if prediction == 1 else "Low"

        # ✅ Generate recommendation
        recommendation = (
            "⚠️ High maternal risk detected. Please consult a doctor immediately!"
            if prediction == 1
            else "✅ Low risk. Maintain a healthy diet and regular checkups."
        )

        result = {'risk': risk, 'recommendation': recommendation}
        print("✅ Sending response:", result)

        return jsonify(result)

    except Exception as e:
        print("❌ Error during prediction:", e)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # ✅ Ensure backend runs on localhost:5000
    app.run(host='127.0.0.1', port=5000, debug=True)
