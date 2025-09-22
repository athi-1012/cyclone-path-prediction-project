import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import joblib

# Load test data (raw, not scaled)
X = np.load("X.npy")               # Input features
y_test = np.load("y_test.npy")     # Actual LAT/LON values (already in real scale)

# Load scalers
X_scaler = joblib.load('D:/download/Cyclone_Impact_Analysis_And_Prediction/cyclone_path/X_scaler.pkl')
latlon_scaler = joblib.load('D:/download/Cyclone_Impact_Analysis_And_Prediction/cyclone_path/lat_lon_scaler_indian_ocean.pkl')

# Scale X_test properly
X_test_raw = X[-len(y_test):]
X_test_scaled = X_scaler.transform(X_test_raw)
X_test_scaled = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# Load trained LSTM model
model = load_model(
    r'D:\download\Cyclone_Impact_Analysis_And_Prediction\cyclone_path\lstm_model_indian_ocean.h5',
    compile=False
)

# Predict LAT and LON (scaled), then inverse transform to real coordinates
y_pred_scaled = model.predict(X_test_scaled)
y_pred = latlon_scaler.inverse_transform(y_pred_scaled)

# If your y_test is already in real LAT/LON values (not scaled), no inverse transform needed
y_actual = y_test  # <- Corrected line

# Visualization: Plot first 200 samples
sample_range = 200
plt.figure(figsize=(12, 6))

# Latitude
plt.subplot(2, 1, 1)
plt.plot(y_actual[:sample_range, 0], label="Actual LAT", color='blue')
plt.plot(y_pred[:sample_range, 0], label="Predicted LAT", color='red')
plt.title("Latitude: Actual vs Predicted")
plt.xlabel("Time Step")
plt.ylabel("Latitude")
plt.legend()
plt.grid(True)

# Longitude
plt.subplot(2, 1, 2)
plt.plot(y_actual[:sample_range, 1], label="Actual LON", color='blue')
plt.plot(y_pred[:sample_range, 1], label="Predicted LON", color='red')
plt.title("Longitude: Actual vs Predicted")
plt.xlabel("Time Step")
plt.ylabel("Longitude")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
