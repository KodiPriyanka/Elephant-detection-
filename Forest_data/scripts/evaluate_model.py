import os
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import xgboost as xgb

def evaluate_xgboost_model(data_path, model_path, scaler_path, label_encoder_path):
    # Load data
    df = pd.read_csv(data_path)

    # Filter only elephants (model was trained only on elephants)
    elephant_df = df[(df["object_type"] == "animal") & (df["animal_type"] == "Elephant")].copy()

    # Recreate synthetic width
    elephant_df["width"] = np.random.uniform(2.5, 4.0, size=len(elephant_df))

    # Recreate synthetic height (same logic used in training)
    half = len(elephant_df) // 2
    heights = np.concatenate([
        np.random.uniform(1.0, 1.9, size=half),       # Sitting
        np.random.uniform(2.1, 3.5, size=len(elephant_df) - half)  # Standing
    ])
    np.random.shuffle(heights)
    elephant_df["height"] = heights

    # Assign posture label
    elephant_df["posture"] = elephant_df["height"].apply(lambda h: "sitting" if h < 2.0 else "standing")

    # Encode target labels using saved encoder
    le = joblib.load(label_encoder_path)
    elephant_df["posture_encoded"] = le.transform(elephant_df["posture"])

    # Prepare features and target
    X = elephant_df[["x", "y", "height", "width"]]
    y_true = elephant_df["posture_encoded"]

    # Load and apply scaler
    scaler = joblib.load(scaler_path)
    X_scaled = scaler.transform(X)

    # Train-test split for evaluation
    _, X_test, _, y_test = train_test_split(X_scaled, y_true, test_size=0.2, random_state=42)

    # Load trained XGBoost model
    model = joblib.load(model_path)

    # Predict
    y_pred = model.predict(X_test).astype(int)

    # Evaluation
    print("Evaluation Report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    evaluate_xgboost_model(
        data_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\Data\raw\synthetic_lidar_forest_data.csv",
        model_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\elephant_posture_xgboost.pkl",
        scaler_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\scaler.pkl",
        label_encoder_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\label_encoder.pkl"
    )
