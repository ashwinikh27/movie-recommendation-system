import streamlit as st
from recommender.engine import (
    load_data,
    create_user_movie_matrix,
    compute_user_similarity,
    compute_item_similarity,
    recommend_movies,
    recommend_movies_item_based
)

st.title("🎬 Movie Recommendation System")

# ---------------- CACHED FUNCTIONS ----------------

@st.cache_data
def get_data():
    return load_data()

@st.cache_data
def get_user_movie_matrix(data):
    return create_user_movie_matrix(data)

@st.cache_data
def get_user_similarity(user_movie_matrix):
    return compute_user_similarity(user_movie_matrix)

@st.cache_data
def get_item_similarity(user_movie_matrix):
    return compute_item_similarity(user_movie_matrix)

# ---------------- LOAD DATA ----------------

data = get_data()
user_movie_matrix = get_user_movie_matrix(data)
similarity_df = get_user_similarity(user_movie_matrix)
item_similarity_df = get_item_similarity(user_movie_matrix)

# ---------------- UI ----------------

user_ids = user_movie_matrix.index.tolist()

selected_user = st.selectbox("Select User ID", user_ids)

recommendation_type = st.radio(
    "Choose Recommendation Type",
    ["User-Based", "Item-Based"]
)

if st.button("Get Recommendations"):

    if recommendation_type == "User-Based":
        recommendations = recommend_movies(
            selected_user,
            user_movie_matrix,
            similarity_df,
            top_n=10
        )
    else:
        recommendations = recommend_movies_item_based(
            selected_user,
            user_movie_matrix,
            item_similarity_df,
            top_n=10
        )

    st.subheader(f"Top 10 Recommendations for User {selected_user}")

    for movie, score in recommendations.items():
        st.write(f"⭐ {movie}")