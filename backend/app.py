import pandas as pd
import os
from fastapi import FastAPI, Query
import joblib, numpy as np, tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

app = FastAPI(title="Movie Recommendation Engine using NLP and Collaborative Filtering")

MODEL_PATH = "../model/ncf.keras"
EMBED_PATH = "../model/embeddings.npy"
USER_MAP_PATH = "../model/mappings/user_map.joblib"
MOVIE_MAP_PATH = "../model/mappings/movie_map.joblib"
MOVIE_TITLE = "../model/mappings/movie_idx_to_title_map.joblib"
MOVIE_META_PATH = "../MovieLens Dataset/movies.csv"

# load artifacts
ncf = tf.keras.models.load_model(MODEL_PATH)
embeddings_norm = np.load(EMBED_PATH)
user_id_map = joblib.load(USER_MAP_PATH)
movie_id_map = joblib.load(MOVIE_MAP_PATH)
movie_titles = joblib.load(MOVIE_TITLE)
# reconstruct inverse map
inv_movie_map = {v:k for k,v in movie_id_map.items()}

# naive train_user_items loader from training CSV if you saved it; otherwise compute or save earlier
# For demo assume you have a csv 'train.csv' with user_idx,movie_idx
train_df = pd.read_csv("train.csv") if os.path.exists("train.csv") else None
train_user_items = {}
if train_df is not None:
    train_user_items = train_df.groupby('user_idx')['movie_idx'].apply(set).to_dict()
# fallback: empty sets if not available
def get_train_seen_for_user_idx(u_idx):
    return train_user_items.get(u_idx, set())

@app.get("/recommend")
def recommend(userId: int = Query(...), k:int = Query(10), cf_weight: float = Query(0.6)):
    if userId not in user_id_map:
        return {"error": "userId not found"}
    u_idx = user_id_map[userId]
    seen = get_train_seen_for_user_idx(u_idx)
    candidates = [i for i in range(len(embeddings_norm)) if i not in seen]
    users = np.array([u_idx]*len(candidates))
    movies = np.array(candidates)
    cf_scores = ncf.predict({'user_idx': users, 'movie_idx': movies}, batch_size=1024).flatten()
    profile = embeddings_norm[list(seen)].mean(axis=0) if len(seen)>0 else embeddings_norm.mean(axis=0)
    content_scores = embeddings_norm[candidates].dot(profile)
    scaler = MinMaxScaler()
    stacked = np.vstack([cf_scores, content_scores]).T
    normed = scaler.fit_transform(stacked)
    hybrid = cf_weight * normed[:,0] + (1-cf_weight) * normed[:,1]
    top_idx = np.argsort(hybrid)[-k:][::-1]
    results=[]
    for idx in top_idx:
        mi = candidates[idx]
        results.append({"movie_idx": int(mi), "movieId": int(inv_movie_map[mi]), "title": movie_titles.get(mi, "Unknown"), "score": float(hybrid[idx])})
    return {"userId": userId, "recommendations": results}