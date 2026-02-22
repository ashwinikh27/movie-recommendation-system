import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from recommender.engine import create_user_movie_matrix, compute_user_similarity

# Load data
ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")
data = pd.merge(ratings, movies, on="movieId")

# Train-test split
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

# Create matrix from train
train_matrix = create_user_movie_matrix(train_data)

# Compute similarity
similarity_df = compute_user_similarity(train_matrix)

predictions = []
actuals = []

for _, row in test_data.iterrows():
    user = row['userId']
    movie = row['title']
    actual_rating = row['rating']

    if user in train_matrix.index and movie in train_matrix.columns:
        similar_users = similarity_df[user].sort_values(ascending=False)
        similar_users = similar_users.drop(user).head(5)

        weighted_sum = 0
        similarity_sum = 0

        for sim_user, sim_score in similar_users.items():
            if movie in train_matrix.columns:
                rating = train_matrix.loc[sim_user, movie]
                if not np.isnan(rating):
                    weighted_sum += sim_score * rating
                    similarity_sum += sim_score

        if similarity_sum > 0:
            predicted_rating = weighted_sum / similarity_sum
            predictions.append(predicted_rating)
            actuals.append(actual_rating)

if len(predictions) > 0:
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    print("RMSE:", rmse)
else:
    print("No predictions made.")