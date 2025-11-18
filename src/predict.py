import joblib
import numpy as np
import pandas as pd
import os

def predict_yield():
    model_path = 'models/crop_yield_model.pkl'
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please run train_model.py first.")
        return

    model = joblib.load(model_path)
    
    print("--- Crop Yield Prediction ---")
    try:
        temp = float(input("Enter Temperature (C): "))
        rain = float(input("Enter Rainfall (mm): "))
        fert = float(input("Enter Fertilizer Usage (kg/ha): "))
        
        # Create a DataFrame with the same feature names as used in training
        features = pd.DataFrame([[temp, rain, fert]], columns=['Temperature', 'Rainfall', 'Fertilizer_Usage'])
        prediction = model.predict(features)[0]
        
        print(f"\nPredicted Yield: {prediction:.2f} tonnes/hectare")
    except ValueError:
        print("Invalid input. Please enter numeric values.")

if __name__ == "__main__":
    predict_yield()
