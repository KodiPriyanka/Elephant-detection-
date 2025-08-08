import pandas as pd
import numpy as np
import os
import joblib
import xgboost as xgb

def predict_elephant_posture_xgboost(data_path, model_path, scaler_path, label_encoder_path, output_csv_path):
    # Load data
    df = pd.read_csv(data_path)

    # Filter only elephants
    elephant_df = df[(df["object_type"] == "animal") & (df["animal_type"] == "Elephant")].copy()

    # Generate synthetic width
    elephant_df["width"] = np.random.uniform(2.5, 4.0, size=len(elephant_df))

    # Generate synthetic height (half sitting, half standing)
    half = len(elephant_df) // 2
    heights = np.concatenate([
        np.random.uniform(1.0, 1.9, size=half),  # Sitting
        np.random.uniform(2.1, 3.5, size=len(elephant_df) - half)  # Standing
    ])
    np.random.shuffle(heights)
    elephant_df["height"] = heights

    # Load scaler and label encoder
    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(label_encoder_path)

    # Prepare features
    X = elephant_df[["x", "y", "height", "width"]]
    X_scaled = scaler.transform(X)

    # Load XGBoost model
    model = joblib.load(model_path)

    # Predict postures
    y_pred = model.predict(X_scaled).astype(int)
    predicted_postures = label_encoder.inverse_transform(y_pred)
    elephant_df["predicted_posture"] = predicted_postures

    # Save predictions to CSV
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    elephant_df.to_csv(output_csv_path, index=False)

    print(f"Prediction complete. Predicted posture for {len(elephant_df)} elephants.")
    print(f"Results saved to: {output_csv_path}")

if __name__ == "__main__":
    predict_elephant_posture_xgboost(
        data_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\Data\raw\synthetic_lidar_forest_data.csv",
        model_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\elephant_posture_xgboost.pkl",
        scaler_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\scaler.pkl",
        label_encoder_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\label_encoder.pkl",
        output_csv_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\predictions\predicted_elephant_postures_xgb.csv"
    )
