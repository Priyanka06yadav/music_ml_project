"""
FastAPI backend for Music Project
Endpoints:
  POST /predict/mood        # predict mood of a song
  POST /predict/hit         # predict if a song will be a hit
  POST /recommend           # recommend similar songs by name
  POST /recommend/new       # recommend for an unreleased song
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.metrics.pairwise import cosine_similarity

# Load artefacts
MODEL_DIR = os.getenv("MODEL_DIR", "models")

gmm          = joblib.load(f"{MODEL_DIR}/gmm.pkl")
rf           = joblib.load(f"{MODEL_DIR}/rf_hit.pkl")
scaler       = joblib.load(f"{MODEL_DIR}/scaler.pkl")
feature_cols = joblib.load(f"{MODEL_DIR}/feature_cols.pkl")
songs_df     = pd.read_parquet(f"{MODEL_DIR}/songs.parquet")

GMM_FEATURES = ["valence", "energy", "danceability", "tempo",
                "acousticness", "speechiness"]
MOOD_NAMES   = {0:"Happy",1:"Calm",2:"Energetic",3:"Happy",4:"Energetic",
                5:"Angry",6:"Angry",7:"Energetic",8:"Calm",9:"Sad"}

app = FastAPI(title="Music Pattern API", version="1.0")


# Schemas

class AudioFeatures(BaseModel):
    valence:          float = Field(..., ge=0, le=1)
    energy:           float = Field(..., ge=0, le=1)
    danceability:     float = Field(..., ge=0, le=1)
    tempo:            float = Field(..., gt=0)
    acousticness:     float = Field(..., ge=0, le=1)
    speechiness:      float = Field(..., ge=0, le=1)
    instrumentalness: Optional[float] = 0.0
    liveness:         Optional[float] = 0.0
    mode:             Optional[int]   = 1

class RecommendByName(BaseModel):
    song_name:      str
    top_n:          int   = 10
    same_mood:      bool  = True
    hits_only:      bool  = True
    hit_threshold:  float = 0.5

class RecommendNewSong(BaseModel):
    features:       AudioFeatures
    top_n:          int   = 10
    same_mood:      bool  = True
    hits_only:      bool  = True
    hit_threshold:  float = 0.5


# Helpers

def predict_mood(feat: AudioFeatures) -> str:
    vec = np.array([[feat.valence, feat.energy, feat.danceability,
                     feat.tempo,   feat.acousticness, feat.speechiness]])
    scaled    = scaler.transform(vec)
    component = gmm.predict(scaled)[0]
    return MOOD_NAMES[component]


def predict_hit_prob(feat: AudioFeatures, mood: str) -> float:
    row = {
        "danceability":     feat.danceability,
        "energy":           feat.energy,
        "mode":             feat.mode,
        "speechiness":      feat.speechiness,
        "acousticness":     feat.acousticness,
        "instrumentalness": feat.instrumentalness,
        "liveness":         feat.liveness,
        "valence":          feat.valence,
        "tempo":            feat.tempo,
        "mood":             mood,
    }
    X = pd.get_dummies(pd.DataFrame([row]), columns=["mood"], drop_first=True)
    X = X.reindex(columns=feature_cols, fill_value=0)
    return float(rf.predict_proba(X)[0, 1])


def _add_hit_prob(df: pd.DataFrame) -> pd.DataFrame:
    """Add hit_probability column to a songs dataframe slice."""
    available = df.columns.tolist()
    hit_cols = [c for c in ["danceability","energy","mode","speechiness","acousticness",
                "instrumentalness","liveness","valence","tempo","mood"] if c in available]
    X = pd.get_dummies(df[hit_cols], columns=["mood"], drop_first=True)
    X = X.reindex(columns=feature_cols, fill_value=0)
    df = df.copy()
    df["hit_probability"] = rf.predict_proba(X)[:, 1]
    return df


def _get_recommendations(input_scaled, input_mood, top_n, same_mood,
                          hits_only, hit_threshold, exclude_idx=None):
    wdf = _add_hit_prob(songs_df)
    all_vecs = scaler.transform(wdf[GMM_FEATURES])
    sims     = cosine_similarity(input_scaled, all_vecs)[0]
    wdf      = wdf.copy()
    wdf["similarity"] = sims

    if exclude_idx is not None:
        wdf = wdf[wdf.index != exclude_idx]

    if same_mood:
        pool = wdf[wdf["mood"] == input_mood]
        if len(pool) >= top_n:
            wdf = pool

    if hits_only:
        pool = wdf[wdf["hit_probability"] >= hit_threshold]
        if len(pool) >= top_n:
            wdf = pool

    top = (wdf.sort_values("similarity", ascending=False)
              .head(top_n)[["track_name","artists","mood",
                             "similarity","hit_probability","popularity"]]
              .reset_index(drop=True))
    top["similarity"]       = top["similarity"].round(4)
    top["hit_probability"]  = (top["hit_probability"] * 100).round(1)
    return top.to_dict(orient="records")


# Endpoints

@app.get("/")
def root():
    return {"message": "Music Pattern API is running 🎵"}


@app.post("/predict/mood")
def mood_endpoint(feat: AudioFeatures):
    mood = predict_mood(feat)
    return {"mood": mood}


@app.post("/predict/hit")
def hit_endpoint(feat: AudioFeatures):
    mood     = predict_mood(feat)
    hit_prob = predict_hit_prob(feat, mood)
    return {
        "mood":            mood,
        "hit_probability": round(hit_prob * 100, 2),
        "is_hit":          hit_prob >= 0.5,
    }


@app.post("/recommend")
def recommend_by_name(req: RecommendByName):
    matches = songs_df[
        songs_df["track_name"].str.lower().str.contains(
            req.song_name.lower(), na=False)]
    if matches.empty:
        raise HTTPException(status_code=404,
                            detail=f"Song '{req.song_name}' not found.")

    row        = matches.iloc[0]
    input_vec  = scaler.transform(pd.DataFrame([row[GMM_FEATURES].to_dict()]))
    input_mood = row["mood"]

    recs = _get_recommendations(input_vec, input_mood, req.top_n,
                                 req.same_mood, req.hits_only,
                                 req.hit_threshold, exclude_idx=row.name)
    return {
        "input_song":  row["track_name"],
        "artist":      row.get("artists", "Unknown"),
        "mood":        input_mood,
        "recommendations": recs,
    }


@app.post("/recommend/new")
def recommend_new(req: RecommendNewSong):
    feat = req.features
    vec  = np.array([[feat.valence, feat.energy, feat.danceability,
                      feat.tempo,   feat.acousticness, feat.speechiness]])
    scaled     = scaler.transform(vec)
    component  = gmm.predict(scaled)[0]
    input_mood = MOOD_NAMES[component]

    recs = _get_recommendations(scaled, input_mood, req.top_n,
                                 req.same_mood, req.hits_only,
                                 req.hit_threshold)
    return {
        "predicted_mood":   input_mood,
        "recommendations":  recs,
    }