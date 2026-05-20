"""
Train GMM (mood) + Random Forest (hit prediction) with MLflow tracking.
Run: python mlflow_tracking/train.py
"""

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import joblib
import os
import kagglehub
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

# Configuration
MLFLOW_URI   = "http://localhost:5000"
EXPERIMENT   = "music_pattern_analysis"
GMM_K        = 10
HIT_THRESHOLD = 70          # popularity > 70 → hit
FEATURES     = ["valence", "energy", "danceability", "tempo",
                "acousticness", "speechiness"]
MOOD_NAMES   = {0:"Happy",1:"Calm",2:"Energetic",3:"Happy",4:"Energetic",
                5:"Angry",6:"Angry",7:"Energetic",8:"Calm",9:"Sad"}

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(EXPERIMENT)


def load_data():
    path = kagglehub.dataset_download("maharshipandya/-spotify-tracks-dataset")
    csv_file = os.path.join(path, "dataset.csv")
    df = pd.read_csv(csv_file)

    df.drop(columns=["Unnamed: 0"], errors="ignore", inplace=True)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df = df[(df["tempo"] != 0) & (df["popularity"] != 0)]
    df.drop(columns=["loudness"], errors="ignore", inplace=True)
    df["hit_song"] = (df["popularity"] > HIT_THRESHOLD).astype(int)
    return df


def train_mood_model(df, scaler):
    X_scaled = scaler.fit_transform(df[FEATURES])
    gmm = GaussianMixture(n_components=GMM_K, covariance_type="full",
                          random_state=42, n_init=5, max_iter=300)
    gmm.fit(X_scaled)
    df["component"] = gmm.predict(X_scaled)
    df["mood"] = df["component"].map(MOOD_NAMES)
    return gmm, df


def train_hit_model(df):
    hit_features = ["danceability", "energy", "mode", "speechiness",
                    "acousticness", "instrumentalness", "liveness",
                    "valence", "tempo", "mood"]
    X = pd.get_dummies(df[hit_features], columns=["mood"], drop_first=True)
    y = df["hit_song"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=100, random_state=42,
                                class_weight="balanced")
    rf.fit(X_train, y_train)

    y_proba = rf.predict_proba(X_test)[:, 1]
    y_pred  = rf.predict(X_test)
    metrics = {
        "roc_auc"  : roc_auc_score(y_test, y_proba),
        "f1"       : f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall"   : recall_score(y_test, y_pred),
    }
    return rf, X.columns.tolist(), metrics


def main():
    print("Loading data …")
    df = load_data()

    scaler = StandardScaler()

    with mlflow.start_run(run_name="music_models"):
        # Mood (GMM)
        print("Training GMM mood model …")
        gmm, df = train_mood_model(df, scaler)
        mlflow.log_param("gmm_components", GMM_K)
        mlflow.log_param("gmm_covariance_type", "full")

        # Hit prediction (RF)
        print("Training Random Forest hit model …")
        rf, feature_cols, metrics = train_hit_model(df)
        mlflow.log_params({"rf_n_estimators": 100, "rf_class_weight": "balanced"})
        mlflow.log_metrics(metrics)
        print("Metrics:", metrics)

        # Log models 
        mlflow.sklearn.log_model(gmm,    "gmm_mood_model")
        mlflow.sklearn.log_model(rf,     "rf_hit_model")
        mlflow.sklearn.log_model(scaler, "scaler")

        # Save locally for FastAPI
        os.makedirs("models", exist_ok=True)
        joblib.dump(gmm,          "models/gmm.pkl")
        joblib.dump(rf,           "models/rf_hit.pkl")
        joblib.dump(scaler,       "models/scaler.pkl")
        joblib.dump(feature_cols, "models/feature_cols.pkl")

        # Save a small song lookup (track_name, artists, audio features)
        lookup_cols = ["track_name", "artists", "popularity", "mood",
                       "hit_song", "mode", "instrumentalness", "liveness"] + FEATURES
        df[lookup_cols].to_parquet("models/songs.parquet", index=False)

        mlflow.log_artifact("models/gmm.pkl")
        mlflow.log_artifact("models/rf_hit.pkl")
        mlflow.log_artifact("models/scaler.pkl")

    print(" Training complete. Models saved to ./models/")


if __name__ == "__main__":
    main()