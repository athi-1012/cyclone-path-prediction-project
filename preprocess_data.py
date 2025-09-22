import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# Set data folder path
data_folder = r"D:\download\Cyclone_Impact_Analysis_And_Prediction\cyclone_path"

# Define file paths
all_dataset_path = os.path.join(data_folder, "ibtracs.ALL.list.v04r01.csv")
indian_ocean_path = os.path.join(data_folder, "ibtracs.NI.list.v04r01.csv")

# Load datasets
df_all = pd.read_csv(all_dataset_path, encoding="latin1", low_memory=False)
df_indian = pd.read_csv(indian_ocean_path, encoding="latin1", low_memory=False)
print("✅ Data loaded successfully!")

# Convert ISO_TIME to datetime and drop NaNs
df_all["ISO_TIME"] = pd.to_datetime(df_all["ISO_TIME"], errors="coerce")
df_indian["ISO_TIME"] = pd.to_datetime(df_indian["ISO_TIME"], errors="coerce")
df_all.dropna(subset=["ISO_TIME"], inplace=True)
df_indian.dropna(subset=["ISO_TIME"], inplace=True)

# Sort by time
df_all.sort_values(by="ISO_TIME", inplace=True)
df_indian.sort_values(by="ISO_TIME", inplace=True)

# Select relevant columns
columns = ["LAT", "LON", "USA_WIND", "USA_PRES", "STORM_SPEED", "STORM_DIR"]
df_all = df_all[columns]
df_indian = df_indian[columns]

# Convert columns to numeric
df_all = df_all.apply(pd.to_numeric, errors="coerce")
df_indian = df_indian.apply(pd.to_numeric, errors="coerce")

# Handle missing values
df_all.fillna(df_all.mean(), inplace=True)
df_indian.fillna(df_indian.mean(), inplace=True)
print("✅ Missing values handled!")


features_to_scale = ["USA_WIND", "USA_PRES", "STORM_SPEED", "STORM_DIR"]
scaler = MinMaxScaler()
scaler.fit(df_all[features_to_scale])  # Fit only on feature columns

# Apply scaling only to selected columns
df_all_scaled = df_all.copy()
df_indian_scaled = df_indian.copy()
df_all_scaled[features_to_scale] = scaler.transform(df_all[features_to_scale])
df_indian_scaled[features_to_scale] = scaler.transform(df_indian[features_to_scale])

# Save the scaler and processed data
scaler_save_path = os.path.join(data_folder, "scaler.pkl")
joblib.dump(scaler, scaler_save_path)
df_all_scaled.to_csv(os.path.join(data_folder, "preprocessed_all_dataset.csv"), index=False)
df_indian_scaled.to_csv(os.path.join(data_folder, "preprocessed_indian_ocean_dataset.csv"), index=False)

print("✅ Preprocessed data saved successfully (LAT & LON NOT normalized)!")
