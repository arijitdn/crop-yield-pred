import pandas as pd
import numpy as np
import os

def generate_data(num_samples=1000):
    np.random.seed(42)
    
    # Generate random data for features
    # Temperature in Celsius (15-35)
    temperature = np.random.uniform(15, 35, num_samples)
    
    # Rainfall in mm (50-300)
    rainfall = np.random.uniform(50, 300, num_samples)
    
    # Fertilizer usage in kg/hectare (0-100)
    fertilizer = np.random.uniform(0, 100, num_samples)
    
    # Simplified yield formula with some noise
    # Yield = 2.5 * Temp + 0.8 * Rain + 1.2 * Fertilizer + Noise
    # This is a linear relationship for simplicity
    noise = np.random.normal(0, 5, num_samples)
    yield_amount = (2.5 * temperature) + (0.8 * rainfall) + (1.2 * fertilizer) + noise
    
    data = pd.DataFrame({
        'Temperature': temperature,
        'Rainfall': rainfall,
        'Fertilizer_Usage': fertilizer,
        'Yield': yield_amount
    })
    
    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)
    
    output_path = 'data/crop_yield_data.csv'
    data.to_csv(output_path, index=False)
    print(f"Data generated successfully at {output_path}")
    print(data.head())

if __name__ == "__main__":
    generate_data()
