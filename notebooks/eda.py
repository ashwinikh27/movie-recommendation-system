import pandas as pd

ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

print("Ratings Shape:", ratings.shape)
print("Movies Shape:", movies.shape)

print("\nRatings Sample:")
print(ratings.head())

print("\nMovies Sample:")
print(movies.head())