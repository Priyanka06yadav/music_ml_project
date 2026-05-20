"""
Streamlit Dashboard for Music Pattern Analysis
Run: streamlit run streamlit_app/dashboard.py
Make sure FastAPI is running at http://localhost:8000
"""

import streamlit as st
import requests
import pandas as pd

API = "http://localhost:8000"

st.set_page_config(page_title="🎵 Music Pattern Analysis", layout="wide")
st.title("🎵 Music Pattern Analysis Dashboard")

tab1, tab2, tab3 = st.tabs(["🎭 Mood Detector", "🏆 Hit Predictor", "🔍 Song Recommender"])


# Shared audio feature sliders

def audio_feature_sliders(prefix=""):
    col1, col2, col3 = st.columns(3)
    with col1:
        valence      = st.slider(f"Valence (happiness)",      0.0, 1.0, 0.5, key=f"{prefix}val")
        energy       = st.slider(f"Energy",                   0.0, 1.0, 0.5, key=f"{prefix}eng")
        danceability = st.slider(f"Danceability",             0.0, 1.0, 0.5, key=f"{prefix}dan")
    with col2:
        tempo        = st.slider(f"Tempo (BPM)",              40.0, 210.0, 120.0, key=f"{prefix}tmp")
        acousticness = st.slider(f"Acousticness",             0.0, 1.0, 0.3, key=f"{prefix}aco")
        speechiness  = st.slider(f"Speechiness",              0.0, 1.0, 0.05, key=f"{prefix}spe")
    with col3:
        instrumentalness = st.slider(f"Instrumentalness",     0.0, 1.0, 0.0, key=f"{prefix}ins")
        liveness     = st.slider(f"Liveness",                 0.0, 1.0, 0.1, key=f"{prefix}liv")
        mode         = st.selectbox(f"Mode", [1, 0], key=f"{prefix}mod")
    return dict(valence=valence, energy=energy, danceability=danceability,
                tempo=tempo, acousticness=acousticness, speechiness=speechiness,
                instrumentalness=instrumentalness, liveness=liveness, mode=mode)


# Tab 1: Mood Detector

with tab1:
    st.subheader("Detect Song Mood")
    st.write("Adjust audio features and predict the mood.")
    feats = audio_feature_sliders("mood_")
    if st.button("🎭 Detect Mood"):
        try:
            r = requests.post(f"{API}/predict/mood", json=feats, timeout=10)
            mood = r.json()["mood"]
            mood_emoji = {"Happy":"😊","Sad":"😢","Energetic":"⚡","Calm":"😌","Angry":"😡"}.get(mood, "🎵")
            st.success(f"Predicted Mood: **{mood_emoji} {mood}**")
        except Exception as e:
            st.error(f"Error: {e}")


# Tab 2: Hit Predictor

with tab2:
    st.subheader("Predict Hit Probability")
    st.write("Will this song become a hit? (Popularity > 70 on Spotify)")
    feats2 = audio_feature_sliders("hit_")
    if st.button("🏆 Predict Hit"):
        try:
            r    = requests.post(f"{API}/predict/hit", json=feats2, timeout=10)
            data = r.json()
            mood      = data["mood"]
            hit_prob  = data["hit_probability"]
            is_hit    = data["is_hit"]

            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Hit Probability", f"{hit_prob}%")
                st.metric("Mood", mood)
            with col_b:
                if is_hit:
                    st.success("✅ Likely a HIT!")
                else:
                    st.warning("❌ Unlikely to be a hit.")
            st.progress(int(hit_prob))
        except Exception as e:
            st.error(f"Error: {e}")


# Tab 3: Recommender

with tab3:
    st.subheader("Song Recommender")
    mode = st.radio("Search by:", ["Song Name (in dataset)", "New / Unreleased Song"])

    top_n      = st.slider("Number of recommendations", 3, 20, 10)
    same_mood  = st.checkbox("Same mood only", value=True)
    hits_only  = st.checkbox("Hits only",      value=True)

    if mode == "Song Name (in dataset)":
        song_name = st.text_input("Song name (partial match ok)", "Shape of You")
        if st.button("🔍 Recommend"):
            try:
                payload = {"song_name": song_name, "top_n": top_n,
                           "same_mood": same_mood, "hits_only": hits_only}
                r    = requests.post(f"{API}/recommend", json=payload, timeout=15)
                data = r.json()
                st.info(f"**{data['input_song']}** by {data['artist']} | Mood: {data['mood']}")
                st.dataframe(pd.DataFrame(data["recommendations"]), use_container_width=True)
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.write("Enter audio features for your new song:")
        feats3 = audio_feature_sliders("rec_")
        if st.button("🔍 Recommend for New Song"):
            try:
                payload = {"features": feats3, "top_n": top_n,
                           "same_mood": same_mood, "hits_only": hits_only}
                r    = requests.post(f"{API}/recommend/new", json=payload, timeout=15)
                data = r.json()
                st.info(f"Predicted Mood: **{data['predicted_mood']}**")
                st.dataframe(pd.DataFrame(data["recommendations"]), use_container_width=True)
            except Exception as e:
                st.error(f"Error: {e}")