import numpy as np
import xgboost as xgb
import os

# Define path to save models
MODEL_PATH = r"D:\download\Cyclone_Impact_Analysis_And_Prediction\models"
os.makedirs(MODEL_PATH, exist_ok=True)  # Create folder if it doesn't exist

# Load training data
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")

# Initialize and train XGBoost model separately for Latitude and Longitude
xgb_model_lat = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, objective="reg:squarederror")
xgb_model_lon = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, objective="reg:squarederror")

xgb_model_lat.fit(X_train, y_train[:, 0])  # Train for Latitude
xgb_model_lon.fit(X_train, y_train[:, 1])  # Train for Longitude

# Save the trained models
xgb_model_lat.save_model(os.path.join(MODEL_PATH, "xgb_model_lat.json"))
xgb_model_lon.save_model(os.path.join(MODEL_PATH, "xgb_model_lon.json"))

print(f"✅ XGBoost models saved successfully at {MODEL_PATH}")
