import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import pandas as pd

# Load test data
test_data_path = "X_test.npy"

if not os.path.exists(test_data_path):
    print(f"Error: {test_data_path} not found. Please check the file path.")
    exit(1)

X_test = np.load(test_data_path)
print(f"✅ X_test loaded successfully! Shape before reshaping: {X_test.shape}")

# Reshape test data for LSTM (assuming single time step per sample)
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))
print(f"🔄 X_test reshaped: {X_test.shape}")

# Load trained LSTM model
model_path = r"D:\download\Cyclone_Impact_Analysis_And_Prediction\cyclone_path\lstm_model_indian_ocean.h5"

if not os.path.exists(model_path):
    print(f"Error: {model_path} not found. Train the model first!")
    exit(1)

try:
    model = load_model(model_path)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"⚠️ Warning: Could not load model normally. Trying with custom_objects.\nError: {e}")
    model = load_model(model_path, custom_objects={'mse': lambda y_true, y_pred: tf.reduce_mean(tf.square(y_true - y_pred))})

# Make predictions
predictions = model.predict(X_test)

# Convert predictions to latitude & longitude format
# Assuming predictions are in normalized form (scale to real lat/lon values)
lat_min, lat_max = 5.0, 25.0  # Example latitude range
lon_min, lon_max = 70.0, 95.0  # Example longitude range

# Convert normalized output to lat/lon values
latitudes = lat_min + (lat_max - lat_min) * predictions[:, 0]
longitudes = lon_min + (lon_max - lon_min) * predictions[:, 1]

# Save as DataFrame
cyclone_path_df = pd.DataFrame({'latitude': latitudes, 'longitude': longitudes})
cyclone_path_df.to_csv("predicted_cyclone_path.csv", index=False)

print(f"📁 Cyclone path saved in 'predicted_cyclone_path.csv'!")
print("🔍 First 5 Predicted Coordinates:\n", cyclone_path_df.head())
