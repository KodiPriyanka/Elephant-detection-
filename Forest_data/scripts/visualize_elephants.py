import pandas as pd
import numpy as np
import os
import joblib
import plotly.graph_objs as go

def visualize_predictions_xgboost(
    data_path,
    model_path,
    scaler_path,
    label_encoder_path,
    output_path=r"C:\Users\priya\OneDrive\Documents\ml\visuals\elephant_predictions_xgb.html"
):
    # Load data
    df = pd.read_csv(data_path)

    # Filter only elephants
    elephant_df = df[(df["object_type"] == "animal") & (df["animal_type"] == "Elephant")].copy()

    # Add static animal label
    elephant_df["Animal"] = "Elephant"

    # Generate synthetic width
    elephant_df["width"] = np.random.uniform(2.5, 4.0, size=len(elephant_df))

    # Generate synthetic height
    half = len(elephant_df) // 2
    heights = np.concatenate([
        np.random.uniform(1.0, 1.9, size=half),      # Sitting
        np.random.uniform(2.1, 3.5, size=len(elephant_df)-half)  # Standing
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

    # Predict posture
    y_pred = model.predict(X_scaled).astype(int)
    predicted_postures = label_encoder.inverse_transform(y_pred)
    elephant_df["predicted_posture"] = predicted_postures

    # Count posture predictions
    posture_counts = elephant_df["predicted_posture"].value_counts()
    total_elephants = len(elephant_df)

    print(f"\nTotal elephants: {total_elephants}")
    print("Predicted posture counts:")
    print(posture_counts)
    print(f"Total predicted: {posture_counts.sum()}")

    # Plotly 3D Scatter
    fig = go.Figure()
    color_map = {'sitting': 'green', 'standing': 'blue'}

    for posture in elephant_df["predicted_posture"].unique():
        subset = elephant_df[elephant_df["predicted_posture"] == posture]
        fig.add_trace(go.Scatter3d(
            x=subset["x"],
            y=subset["y"],
            z=subset["height"],
            mode='markers',
            marker=dict(size=5, color=color_map[posture], opacity=0.7),
            name=f"{posture} ({len(subset)})",
            text=[f"Posture: {p}" for p in subset["predicted_posture"]],
            hoverinfo='text'
        ))

    # Plot title
    fig.update_layout(
        title=f"Predicted Elephant Posture (Sitting: {posture_counts.get('sitting', 0)}, Standing: {posture_counts.get('standing', 0)}, Total: {total_elephants})",
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Height'
        )
    )

    # Save as interactive HTML
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.write_html(output_path)

    print(f"\nVisualization saved to: {output_path}")

if __name__ == "__main__":
    visualize_predictions_xgboost(
        data_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\Data\raw\synthetic_lidar_forest_data.csv",
        model_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\elephant_posture_xgboost.pkl",
        scaler_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\scaler.pkl",
        label_encoder_path=r"C:\Users\priya\OneDrive\Documents\Forest_data\models\label_encoder.pkl"
    )
