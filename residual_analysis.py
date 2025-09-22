import numpy as np
import matplotlib.pyplot as plt

# Load true values and predictions
y_test = np.load("y_test.npy")  # True values
predictions_lstm = np.load(r"D:\download\Cyclone_Impact_Analysis_And_Prediction\cyclone_path\predicted_cyclone_path.npy")  # LSTM predictions
predictions_xgboost = np.load("predicted_cyclone_path_xgboost.npy")  # XGBoost predictions

# Calculate residuals
residuals_lstm = y_test - predictions_lstm
residuals_xgboost = y_test - predictions_xgboost

# Plot residuals for LSTM
plt.figure(figsize=(10, 5))
plt.scatter(range(len(residuals_lstm)), residuals_lstm[:, 0], color='red', alpha=0.6, label='Latitude Residuals')
plt.scatter(range(len(residuals_lstm)), residuals_lstm[:, 1], color='blue', alpha=0.6, label='Longitude Residuals')
plt.title('LSTM Residuals')
plt.xlabel('Index')
plt.ylabel('Residual')
plt.legend()
plt.show()

# Plot residuals for XGBoost
plt.figure(figsize=(10, 5))
plt.scatter(range(len(residuals_xgboost)), residuals_xgboost[:, 0], color='green', alpha=0.6, label='Latitude Residuals')
plt.scatter(range(len(residuals_xgboost)), residuals_xgboost[:, 1], color='orange', alpha=0.6, label='Longitude Residuals')
plt.title('XGBoost Residuals')
plt.xlabel('Index')
plt.ylabel('Residual')
plt.legend()
plt.show()
