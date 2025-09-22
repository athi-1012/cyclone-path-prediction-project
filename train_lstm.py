
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


data_dir = 'D:/download/Cyclone_Impact_Analysis_And_Prediction/cyclone_path'
X_train = np.load(f'{data_dir}/X_train.npy')
y_train = np.load(f'{data_dir}/y_train.npy')
X_test = np.load(f'{data_dir}/X_test.npy')
y_test = np.load(f'{data_dir}/y_test.npy')

latlon_scaler = MinMaxScaler()
y_train_scaled = latlon_scaler.fit_transform(y_train)
y_test_scaled = latlon_scaler.transform(y_test)

joblib.dump(latlon_scaler, f'{data_dir}/lat_lon_scaler_indian_ocean.pkl')

X_train_lstm = X_train.reshape(-1, 1, 4)
X_test_lstm = X_test.reshape(-1, 1, 4)

model = Sequential([
    LSTM(64, activation='relu', input_shape=(1, 4)),
    Dense(32, activation='relu'),
    Dense(2)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

model.fit(X_train_lstm, y_train_scaled, epochs=50, batch_size=16, verbose=1)

loss, mae = model.evaluate(X_test_lstm, y_test_scaled, verbose=0)
print(f"📊 Test Loss: {loss:.4f} | Test MAE: {mae:.4f}")

model.save(f'{data_dir}/lstm_model_indian_ocean_split.h5')
print("✅ Model trained and saved successfully.")

