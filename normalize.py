import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

# 📥 Load the preprocessed (unnormalized) Indian Ocean dataset
df = pd.read_csv('D:/download/Cyclone_Impact_Analysis_And_Prediction/cyclone_path/preprocessed_indian_ocean_dataset.csv')

# 🎯 Separate features and target
feature_cols = ['USA_WIND', 'USA_PRES', 'STORM_SPEED', 'STORM_DIR']
target_cols = ['LAT', 'LON']

# 1️⃣ Normalize input features
feature_scaler = MinMaxScaler()
df[feature_cols] = feature_scaler.fit_transform(df[feature_cols])

# 2️⃣ Normalize target columns (LAT, LON)
target_scaler = MinMaxScaler()
df[target_cols] = target_scaler.fit_transform(df[target_cols])

# 💾 Save normalized data to new CSV
df.to_csv('D:/download/Cyclone_Impact_Analysis_And_Prediction/cyclone_path/normalized_data.csv', index=False)

# 💾 Save both scalers for reuse during inference
joblib.dump(feature_scaler, 'feature_scaler_indian_ocean.pkl')
joblib.dump(target_scaler, 'lat_lon_scaler_indian_ocean.pkl')

print("✅ All features and targets normalized and saved successfully.")
