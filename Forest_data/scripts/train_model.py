import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report
import joblib
import xgboost as xgb

def train_elephant_posture_model(input_csv, model_output_path):
    # Load the CSV file
    df = pd.read_csv(input_csv)

    # Filter only elephant data
    elephant_df = df[(df["object_type"] == "animal") & (df["animal_type"] == "Elephant")].copy()

    # Add synthetic width (elephants are large)
    elephant_df["width"] = np.random.uniform(2.5, 4.0, size=len(elephant_df))

    # Assign synthetic height: half sitting (<2.0), half standing (>=2.0)
    half = len(elephant_df) // 2
    heights = np.concatenate([
        np.random.uniform(1.0, 1.9, size=half),       # sitting
        np.random.uniform(2.1, 3.5, size=len(elephant_df)-half)  # standing
    ])
    np.random.shuffle(heights)
    elephant_df["height"] = heights

    # Create posture column based on height
    elephant_df["posture"] = elephant_df["height"].apply(lambda h: "sitting" if h < 2.0 else "standing")

    # Encode posture
    le = LabelEncoder()
    elephant_df["posture_encoded"] = le.fit_transform(elephant_df["posture"])  # sitting=0, standing=1

    # Features and target
    X = elephant_df[["x", "y", "height", "width"]]
    y = elephant_df["posture_encoded"]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Train XGBoost model
    model = xgb.XGBClassifier(eval_metric='logloss', random_state=42)
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Debug output
    print("y_test distribution:", np.bincount(y_test))
    print("y_pred distribution:", np.bincount(y_pred))

    # Evaluation
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save model and encoders
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    joblib.dump(model, model_output_path)
    joblib.dump(scaler, os.path.join(os.path.dirname(model_output_path), "scaler.pkl"))
    joblib.dump(le, os.path.join(os.path.dirname(model_output_path), "label_encoder.pkl"))
    print(f"Model and encoders saved to: {model_output_path}")

# Run
train_elephant_posture_model(
    input_csv=r"C:\Users\priya\OneDrive\Documents\Forest_data\Data\raw\synthetic_lidar_forest_data.csv",
    model_output_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\elephant_posture_xgboost.pkl"
)
