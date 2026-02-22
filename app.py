import streamlit as st
from recommender.engine import (
    load_data,
    create_user_movie_matrix,
    compute_user_similarity,
    compute_item_similarity,
    recommend_movies,
    recommend_movies_item_based
)

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
# 🎬 Movie Recommendation System
### Discover movies tailored just for you
""")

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

st.sidebar.header("🎯 Recommendation Settings")

selected_user = st.sidebar.selectbox("Select User ID", user_ids)

st.markdown("## 👤 User Profile Summary")

user_ratings = user_movie_matrix.loc[selected_user]
watched_count = user_ratings[user_ratings > 0].count()

st.write(f"User {selected_user} has rated **{watched_count} movies**.")

recommendation_type = st.sidebar.radio(
    "Choose Recommendation Type",
    ["User-Based", "Item-Based"]
)

generate = st.sidebar.button("Get Recommendations")

if generate:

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

    st.markdown("## 🎬 Recommended For You")

    movies = list(recommendations.items())

    for i in range(0, len(movies), 3):
        cols = st.columns(3)

        for col, (movie, score) in zip(cols, movies[i:i+3]):
            with col:
                st.markdown(
                    f"""
                    <div style="
                        background-color:#1e1e1e;
                        padding:15px;
                        border-radius:10px;
                        margin-bottom:20px;
                    ">
                        <h4 style="color:#FFD700;">{movie}</h4>
                        <p>⭐ Predicted Rating: <b>{round(score,2)} / 5</b></p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )