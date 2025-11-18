import joblib
import numpy as np
import os

def verify():
    model_path = 'models/crop_yield_model.pkl'
    if not os.path.exists(model_path):
        print(f"FAIL: {model_path} not found.")
        return

    try:
        model = joblib.load(model_path)
        # Test with some dummy values
        # Temp=25, Rain=150, Fert=50
        # Expected approx: 2.5*25 + 0.8*150 + 1.2*50 = 62.5 + 120 + 60 = 242.5
        features = np.array([[25, 150, 50]])
        prediction = model.predict(features)[0]
        
        print(f"Test Prediction Input: Temp=25, Rain=150, Fert=50")
        print(f"Predicted Yield: {prediction:.2f}")
        
        if 200 < prediction < 300:
            print("SUCCESS: Prediction is within expected range.")
        else:
            print(f"WARNING: Prediction {prediction} seems off.")
            
    except Exception as e:
        print(f"FAIL: Error during prediction: {e}")

if __name__ == "__main__":
    verify()
