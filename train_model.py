import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load dataset

data = pd.read_csv('health_data.csv')

# Encode smoking and risk columns

le_smoking = LabelEncoder()
le_risk = LabelEncoder()

# Convert text to numbers

data['smoking'] = le_smoking.fit_transform(data['smoking'])
data['risk'] = le_risk.fit_transform(data['risk'])

# Features and target

X = data[['age', 'bmi', 'blood_pressure', 'glucose', 'smoking']]
y = data['risk']

# Train model

model = DecisionTreeClassifier()
model.fit(X, y)

# Save model and encoders

joblib.dump(model, 'health_model.pkl')
joblib.dump(le_smoking, 'smoking_encoder.pkl')
joblib.dump(le_risk, 'risk_encoder.pkl')

print('Health Risk Model Trained Successfully')