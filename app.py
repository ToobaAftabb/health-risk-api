from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load model and encoders
model = joblib.load('health_model.pkl')
le_smoking = joblib.load('smoking_encoder.pkl')
le_risk = joblib.load('risk_encoder.pkl')

@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    age = data['age']
    bmi = data['bmi']
    bp = data['blood_pressure']
    glucose = data['glucose']
    smoking = le_smoking.transform([data['smoking']])[0]

    prediction = model.predict([[age, bmi, bp, glucose, smoking]])

    result = le_risk.inverse_transform(prediction)[0]

    return jsonify({
        'Health Risk Prediction': result
    })

if __name__ == '__main__':
    app.run(debug=True)