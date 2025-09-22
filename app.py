from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import folium
import os

app = Flask(__name__)

MODEL_DIR = 'D:/download/Cyclone_Impact_Analysis_And_Prediction/cyclone_path'
model = load_model(f'{MODEL_DIR}/lstm_model_indian_ocean_split.h5', compile=False)
X_scaler = joblib.load(f'{MODEL_DIR}/X_scaler.pkl')

print(" Model and scalers loaded successfully.")

latlon_min = np.array([-40.0, 30.0])
latlon_max = np.array([30.0, 120.0])
print(f"🌍 Lat/Lon Scaler Range (Manual): Min = {latlon_min}, Max = {latlon_max}")

def generate_animated_map(path_points):
    os.makedirs('static', exist_ok=True)
    map_path = 'static/predicted_map.html'

    if not path_points:
        return map_path

    start_lat, start_lon = path_points[0]
    cyclone_map = folium.Map(location=[start_lat, start_lon], zoom_start=5)

    folium.Marker([start_lat, start_lon], popup="Start", icon=folium.Icon(color='green')).add_to(cyclone_map)
    folium.PolyLine(path_points, color="blue", weight=2.5, opacity=0.8).add_to(cyclone_map)

    for idx, (lat, lon) in enumerate(path_points[1:-1], 1):
        folium.CircleMarker(
            location=[lat, lon],
            radius=5,
            popup=f"Step {idx}",
            color='orange',
            fill=True,
            fill_color='orange'
        ).add_to(cyclone_map)

    final_lat, final_lon = path_points[-1]
    folium.Marker([final_lat, final_lon], popup="Final Prediction", icon=folium.Icon(color='red')).add_to(cyclone_map)

    cyclone_map.save(map_path)
    return map_path


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        wind_speed = float(request.form['usa_wind'])
        pressure = float(request.form['usa_pres'])
        storm_speed = float(request.form['storm_speed'])
        storm_direction = float(request.form['storm_dir'])

        input_features = np.array([[wind_speed, pressure, storm_speed, storm_direction]], dtype=np.float32)
        scaled_input = X_scaler.transform(input_features)
        input_sequence = np.reshape(scaled_input, (1, 1, scaled_input.shape[1]))

        path_points = []
        steps = 5

        for step in range(steps):
            prediction = model.predict(input_sequence, verbose=0)[0]
            lat, lon = prediction

            print(f"[DEBUG] Scaled prediction: {prediction}")
            print(f"[DEBUG] Raw model prediction (Lat, Lon): ({lat}, {lon})")

            latitude = float(lat)  
            longitude = float(np.clip(lon, 30.0, 120.0)) 

            print(f"[DEBUG] Used Lat/Lon for path: ({latitude:.4f}, {longitude:.4f})")

            path_points.append((latitude, longitude))

            wind_speed = max(0, wind_speed - 1)
            pressure = min(1013, pressure + 1)
            storm_speed = max(0, storm_speed - 0.5)
            storm_direction = (storm_direction + 2) % 360

            updated_features = np.array([[wind_speed, pressure, storm_speed, storm_direction]], dtype=np.float32)
            scaled_updated = X_scaler.transform(updated_features)
            input_sequence = np.reshape(scaled_updated, (1, 1, scaled_updated.shape[1]))

        final_lat, final_lon = path_points[-1]
        map_path = generate_animated_map(path_points)

        status = "✅ Prediction complete."
        if final_lat < -40 or final_lat > 30:
            status = "⚠️ Warning: Latitude may be outside expected cyclone regions."

        return jsonify({
            'latitude': round(final_lat, 4),
            'longitude': round(final_lon, 4),
            'status': status,
            'map_url': map_path
        })

    except Exception as e:
        print(f"[ERROR] Exception during prediction: {e}")
        return jsonify({'error': 'Prediction failed', 'details': str(e)})


if __name__ == '__main__':
    app.run(debug=True)
