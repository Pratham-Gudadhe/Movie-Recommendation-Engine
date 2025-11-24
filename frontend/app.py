import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# Load Artifacts
# -----------------------------
MODEL_PATH = "../model/ncf.keras"
EMBED_PATH = "../model/embeddings.npy"
USER_MAP_PATH = "../model/mappings/user_map.joblib"
MOVIE_MAP_PATH = "../model/mappings/movie_map.joblib"
MOVIE_TITLE = "../model/mappings/movie_idx_to_title_map.joblib"
TRAIN_PATH = "../model/train.csv"

@st.cache_resource
def load_models():
    ncf = tf.keras.models.load_model(MODEL_PATH)
    embeddings_norm = np.load(EMBED_PATH)
    user_map = joblib.load(USER_MAP_PATH)
    movie_map = joblib.load(MOVIE_MAP_PATH)
    movie_titles = joblib.load(MOVIE_TITLE)
    return ncf, embeddings_norm, user_map, movie_map, movie_titles

@st.cache_data
def load_train():
    df = pd.read_csv(TRAIN_PATH)
    return df.groupby("user_idx")["movie_idx"].apply(set).to_dict()

ncf, embeddings_norm, user_id_map, movie_id_map, movie_titles = load_models()
train_user_items = load_train()

# reverse map
reverse_movie_map = {v: k for k, v in movie_id_map.items()}

# ------------------------------------
# Hybrid Recommendation Function
# ------------------------------------
def hybrid_recommend(user_id, top_n=10, cf_weight=0.6):

    if user_id not in user_id_map:
        return None, "User not found in training data."

    user_index = user_id_map[user_id]
    seen = train_user_items.get(user_index, set())

    # Generate candidate movies (exclude watched)
    all_movies = np.arange(len(embeddings_norm))
    candidates = np.array([m for m in all_movies if m not in seen])

    # Collaborative Filtering Predictions
    user_indices = np.full_like(candidates, user_index)
    cf_scores = ncf.predict(
        {"user_idx": user_indices, "movie_idx": candidates},
        batch_size=1024,
        verbose=0
    ).flatten()

    # Content-Based Profile Vector
    if len(seen) > 0:
        profile = embeddings_norm[list(seen)].mean(axis=0)
    else:
        profile = embeddings_norm.mean(axis=0)

    # Content-based scores
    content_scores = embeddings_norm[candidates].dot(profile)

    # Normalize both CF & Content scores
    stacked = np.vstack([cf_scores, content_scores]).T
    normed = MinMaxScaler().fit_transform(stacked)

    hybrid = cf_weight * normed[:, 0] + (1 - cf_weight) * normed[:, 1]

    # Select top movies
    top_idx = np.argsort(hybrid)[-top_n:][::-1]

    results = []
    for idx in top_idx:
        movie_idx = candidates[idx]
        movie_id = reverse_movie_map[movie_idx]
        title = movie_titles.get(movie_idx, "Unknown")
        results.append(title)

    return results, None


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("Movie Recommendation Engine")

user_id_input = st.number_input(
    "Enter a User ID (from MovieLens 1M dataset):",
    min_value=1,
    max_value=6040
)

cf_weight = st.slider(
    "Collaborative Filtering Weight (Hybrid)",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
)

top_n = st.slider(
    "Number of recommendations:",
    min_value=5,
    max_value=20,
    value=10
)

if st.button("Get Recommendations"):
    with st.spinner("Generating recommendations..."):
        movies_list, error = hybrid_recommend(
            int(user_id_input),
            top_n,
            cf_weight
        )

    if error:
        st.error(error)
    else:
        st.subheader("Recommended Movies:")
        for i, m in enumerate(movies_list, 1):
            st.write(f"**{i}. {m}**")