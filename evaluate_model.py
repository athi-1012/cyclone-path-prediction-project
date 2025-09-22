import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# 📂 Load required files
data_folder = r"D:\download\Cyclone_Impact_Analysis_And_Prediction\cyclone_path"
scaler = joblib.load(os.path.join(data_folder, "scaler.pkl"))
y_test = np.load(os.path.join(data_folder, "y_test.npy"))
predictions_lstm = np.load(os.path.join(data_folder, "predicted_cyclone_path.npy"))
predictions_xgb = np.load(os.path.join(data_folder, "predicted_cyclone_path_xgboost.npy"))

# 🛠 Ensure predictions_xgb is 2D
if predictions_xgb.ndim == 1:
    predictions_xgb = predictions_xgb.reshape(-1, 2)

# 🧠 Get number of features from the scaler
num_features = getattr(scaler, 'n_features_in_', 2)  # fallback to 2 if not found

# ➕ Pad y_test and predictions to match scaler dimensions
def pad_array(arr, target_features):
    if arr.shape[1] < target_features:
        padding = np.zeros((arr.shape[0], target_features - arr.shape[1]))
        return np.hstack((arr, padding))
    return arr

y_test_padded = pad_array(y_test, num_features)
lstm_predictions_padded = pad_array(predictions_lstm, num_features)
xgb_predictions_padded = pad_array(predictions_xgb, num_features)

# 🔁 Inverse transform and trim to original 2 columns (lat, lon)
y_test_original = scaler.inverse_transform(y_test_padded)[:, :2]
lstm_predictions_original = scaler.inverse_transform(lstm_predictions_padded)[:, :2]
xgb_predictions_original = scaler.inverse_transform(xgb_predictions_padded)[:, :2]

print("✅ Inverse transformation completed!")

# 📈 Evaluation metrics
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    epsilon = 1e-6
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100
    r2 = r2_score(y_true, y_pred)

    print(f"\n📊 {model_name} Performance:")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"R²: {r2:.4f}")
    return mae, rmse, mape, r2

# 📊 Compare both models
lstm_metrics = evaluate_model(y_test_original, lstm_predictions_original, "LSTM Model")
xgb_metrics = evaluate_model(y_test_original, xgb_predictions_original, "XGBoost Model")

# 🧾 Save to CSV
comparison_df = pd.DataFrame({
    "Model": ["LSTM", "XGBoost"],
    "MAE": [lstm_metrics[0], xgb_metrics[0]],
    "RMSE": [lstm_metrics[1], xgb_metrics[1]],
    "MAPE": [lstm_metrics[2], xgb_metrics[2]],
    "R2": [lstm_metrics[3], xgb_metrics[3]]
})
results_csv_path = os.path.join(data_folder, "model_comparison_results.csv")
comparison_df.to_csv(results_csv_path, index=False)
print(f"\n📄 Model comparison results saved to {results_csv_path}")

# 📍 Plot predicted vs actual paths
plt.figure(figsize=(10, 6))
plt.plot(y_test_original[:, 0], y_test_original[:, 1], 'bo-', label="Actual Path", alpha=0.6)
plt.plot(lstm_predictions_original[:, 0], lstm_predictions_original[:, 1], 'rx--', label="LSTM Prediction", alpha=0.6)
plt.plot(xgb_predictions_original[:, 0], xgb_predictions_original[:, 1], 'gs--', label="XGBoost Prediction", alpha=0.6)
plt.xlabel("Latitude")
plt.ylabel("Longitude")
plt.title("Cyclone Path Prediction: Actual vs. Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 🔍 Residuals for Latitude
residuals_lstm_lat = y_test_original[:, 0] - lstm_predictions_original[:, 0]
residuals_xgb_lat = y_test_original[:, 0] - xgb_predictions_original[:, 0]

plt.figure(figsize=(10, 5))
plt.plot(residuals_lstm_lat, 'rx', label="LSTM Residuals (Lat)", alpha=0.6)
plt.plot(residuals_xgb_lat, 'gs', label="XGBoost Residuals (Lat)", alpha=0.6)
plt.axhline(0, color='black', linestyle='--')
plt.xlabel("Sample Index")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residuals (Latitude)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
