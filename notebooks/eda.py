import pandas as pd

ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

# Merge ratings with movie titles
data = pd.merge(ratings, movies, on="movieId")

print("Merged Data Shape:", data.shape)
print("\nSample Data:")
print(data.head())

# Create User-Movie Matrix
user_movie_matrix = data.pivot_table(index="userId", columns="title", values="rating")

print("\nUser-Movie Matrix Shape:", user_movie_matrix.shape)
print(user_movie_matrix.head())

# Replace NaN with 0
user_movie_matrix_filled = user_movie_matrix.fillna(0)

print("\nMatrix After Filling NaN:")
print(user_movie_matrix_filled.head())

from sklearn.metrics.pairwise import cosine_similarity

# Calculate cosine similarity
user_similarity = cosine_similarity(user_movie_matrix_filled)

print("\nUser Similarity Matrix Shape:", user_similarity.shape)

user_similarity_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)

print("\nUser Similarity Sample:")
print(user_similarity_df.head())

# Choose a user (example: user 1)
target_user = 1

# Get similarity scores for that user
similar_users = user_similarity_df[target_user].sort_values(ascending=False)

print("\nTop 10 Similar Users to User 1:")
print(similar_users.head(10))

# Remove the user itself
similar_users = similar_users.drop(target_user)

# Take top 5 similar users
top_5_users = similar_users.head(5).index

print("\nTop 5 Similar Users (excluding user itself):")
print(top_5_users)

# Movies watched by target user
target_user_movies = user_movie_matrix.loc[target_user]
watched_movies = target_user_movies[target_user_movies > 0].index

# Movies watched by similar users
similar_users_movies = user_movie_matrix.loc[top_5_users]

# Average ratings of similar users
mean_ratings = similar_users_movies.mean().sort_values(ascending=False)

# Recommend movies not watched by target user
recommended_movies = mean_ratings[~mean_ratings.index.isin(watched_movies)].head(10)

print("\nTop 10 Recommended Movies for User 1:")
print(recommended_movies)