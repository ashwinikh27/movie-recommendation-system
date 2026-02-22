import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def load_data():
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")
    data = pd.merge(ratings, movies, on="movieId")
    return data


def create_user_movie_matrix(data):
    # Keep only movies with at least 30 ratings
    movie_counts = data['title'].value_counts()
    popular_movies = movie_counts[movie_counts >= 100].index

    filtered_data = data[data['title'].isin(popular_movies)]

    user_movie_matrix = filtered_data.pivot_table(
        index="userId",
        columns="title",
        values="rating"
    )

    return user_movie_matrix


def compute_user_similarity(user_movie_matrix):
    user_movie_matrix_filled = user_movie_matrix.fillna(0)
    similarity = cosine_similarity(user_movie_matrix_filled)
    similarity_df = pd.DataFrame(
        similarity,
        index=user_movie_matrix.index,
        columns=user_movie_matrix.index
    )
    return similarity_df

def compute_item_similarity(user_movie_matrix):
    user_movie_matrix_filled = user_movie_matrix.fillna(0)
    item_similarity = cosine_similarity(user_movie_matrix_filled.T)

    item_similarity_df = pd.DataFrame(
        item_similarity,
        index=user_movie_matrix.columns,
        columns=user_movie_matrix.columns
    )

    return item_similarity_df


def recommend_movies(user_id, user_movie_matrix, similarity_df, top_n=10):
    similar_users = similarity_df[user_id].sort_values(ascending=False)
    similar_users = similar_users.drop(user_id)

    top_users = similar_users.head(5)

    watched_movies = user_movie_matrix.loc[user_id]
    watched_movies = watched_movies[watched_movies > 0].index

    scores = {}
    similarity_sums = {}

    for similar_user, similarity_score in top_users.items():
        user_ratings = user_movie_matrix.loc[similar_user]

        for movie, rating in user_ratings.items():
            if movie not in watched_movies and rating > 0:

                scores[movie] = scores.get(movie, 0) + similarity_score * rating
                similarity_sums[movie] = similarity_sums.get(movie, 0) + similarity_score

    predicted_ratings = {
        movie: scores[movie] / similarity_sums[movie]
        for movie in scores
        if similarity_sums[movie] != 0
    }

    return pd.Series(predicted_ratings).sort_values(ascending=False).head(top_n)

def recommend_movies_item_based(user_id, user_movie_matrix, item_similarity_df, top_n=10):
    user_ratings = user_movie_matrix.loc[user_id].dropna()
    user_ratings = user_ratings[user_ratings > 0]

    scores = {}
    similarity_sums = {}

    for movie, rating in user_ratings.items():
        similar_movies = item_similarity_df[movie]

        for similar_movie, similarity_score in similar_movies.items():
            if similar_movie not in user_ratings.index:

                scores[similar_movie] = scores.get(similar_movie, 0) + similarity_score * rating
                similarity_sums[similar_movie] = similarity_sums.get(similar_movie, 0) + similarity_score

    predicted_ratings = {
        movie: scores[movie] / similarity_sums[movie]
        for movie in scores
        if similarity_sums[movie] != 0
    }

    return pd.Series(predicted_ratings).sort_values(ascending=False).head(top_n)