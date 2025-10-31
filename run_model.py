"""
Road Accident Severity - Linear Regression (synthetic data)
Generated: 2025-10-30T12:08:02.975473Z

Files:
- synthetic_road_accident_data.csv : generated dataset
- accident_severity_model.pkl : saved sklearn LinearRegression model
- example_prediction.json : example input + predicted score
- model_coefficients.csv : learned coefficients

To reproduce locally:
1. pip install pandas scikit-learn matplotlib joblib
2. python run_model.py
"""
import joblib
import pandas as pd
model = joblib.load("accident_severity_model.pkl")
print("Model loaded. Coefficients:")
print(pd.read_csv("model_coefficients.csv"))
