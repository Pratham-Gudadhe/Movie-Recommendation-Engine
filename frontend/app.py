import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# -----------------------------
# Load Artifacts
# -----------------------------
MODEL_PATH = "model/ncf.keras"
EMBED_PATH = "model/embeddings.npy"
USER_MAP_PATH = "model/mappings/users_map.joblib"
MOVIE_MAP_PATH = "model/mappings/movies_map.joblib"
MOVIE_META_PATH = "MovieLens Dataset/movies.csv"


@st.cache_resource
def load_models():
    ncf = tf.keras.models.load_model("ncf.keras")
    embeddings_norm = np.load("embeddings.npy")
    user_map = joblib.load("user_map.joblib")
    movie_map = joblib.load("movie_map.joblib")
    return ncf, embeddings_norm, user_map, movie_map

@st.cache_data
def load_metadata():
    return pd.read_csv("movies.csv")

ncf, embeddings_norm, user_id_map, movie_id_map = load_models()
movies = load_metadata()

# Reverse map movieId → index
reverse_movie_map = {v: k for k, v in movie_id_map.items()}

# ------------------------------------
# Hybrid Recommendation Function
# ------------------------------------
def hybrid_recommend(user_id, top_n=10, alpha=0.5):
    """
    alpha = 0.5 → equal weight between content & NCF
    """
    if user_id not in user_id_map:
        return None, "User not found in training data."

    user_index = user_id_map[user_id]

    # 1️⃣ Collaborative Filtering (NCF predictions)
    all_movie_indices = np.arange(len(movie_id_map))
    user_indices = np.full_like(all_movie_indices, user_index)

    ncf_scores = ncf.predict(
        [user_indices, all_movie_indices],
        batch_size=2048,
        verbose=0
    ).flatten()

    # 2️⃣ Content-based score = cosine similarity to all movies
    content_scores = embeddings_norm @ embeddings_norm.T[user_index]

    # 3️⃣ Hybrid Score
    final_scores = alpha * ncf_scores + (1 - alpha) * content_scores

    # Rank top movies
    top_indices = final_scores.argsort()[::-1][:top_n]

    recommended_movies = []
    for idx in top_indices:
        movie_id = reverse_movie_map[idx]
        title_row = movies[movies.movieId == movie_id]["title"].values
        if len(title_row) > 0:
            recommended_movies.append(title_row[0])

    return recommended_movies, None


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("Movie Recommendation Engine")

user_id_input = st.number_input(
    "Enter a User ID (from MovieLens 1M dataset):",
    min_value=1,
    max_value=6040
)

alpha = st.slider(
    "Hybrid Weight (0 = only content, 1 = only NCF)",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
)

top_n = st.slider(
    "Number of recommendations:",
    min_value=5,
    max_value=20,
    value=10
)

if st.button("Get Recommendations"):
    with st.spinner("Generating recommendations..."):
        movies_list, error = hybrid_recommend(int(user_id_input), top_n, alpha)

    if error:
        st.error(error)
    else:
        st.subheader("Recommended Movies:")
        for i, m in enumerate(movies_list, 1):
            st.write(f"**{i}. {m}**")