import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Set data folder path
data_folder = r"D:\download\Cyclone_Impact_Analysis_And_Prediction\cyclone_path"

# Load the preprocessed Indian Ocean dataset
dataset_path = os.path.join(data_folder, "preprocessed_indian_ocean_dataset.csv")
df = pd.read_csv(dataset_path)
print("✅ Indian Ocean dataset loaded successfully!")

# Define input features and target columns
features = ["USA_WIND", "USA_PRES", "STORM_SPEED", "STORM_DIR"]
target = ["LAT", "LON"]

# Extract features and target variables
X = df[features].values
y = df[target].values

# Normalize only input features (not target)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Reshape X for LSTM input: [samples, time_steps=1, features]
X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, shuffle=True)

# Save the split data
np.save(os.path.join(data_folder, "X_train.npy"), X_train)
np.save(os.path.join(data_folder, "y_train.npy"), y_train)
np.save(os.path.join(data_folder, "X_test.npy"), X_test)
np.save(os.path.join(data_folder, "y_test.npy"), y_test)

print("✅ Train-Test split completed and saved successfully!")
print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
