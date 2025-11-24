import pandas as pd
import joblib

# Load ratings
ratings = pd.read_csv(
    "ratings.dat",
    sep="::",
    engine="python",
    header=None,
    names=["userId", "movieId", "rating", "timestamp"],
    encoding="latin-1"
)

# Load mappings
user_map = joblib.load("../model/mappings/user_map.joblib")
movie_map = joblib.load("../model/mappings/movie_map.joblib")

# Convert IDs to indices
ratings = ratings[ratings["movieId"].isin(movie_map.keys())]

ratings["user_idx"] = ratings["userId"].map(user_map)
ratings["movie_idx"] = ratings["movieId"].map(movie_map)

# Keep required columns
train = ratings[["user_idx", "movie_idx"]]

# Save train.csv
train.to_csv("../model/train.csv", index=False)

print("train.csv created successfully!")