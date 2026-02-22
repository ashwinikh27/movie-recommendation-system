# Movie Recommendation System

- This is a simple movie recommendation system built using Python and Streamlit.  
- It suggests movies to users based on rating patterns from the MovieLens dataset.

---

## What This Project Does

The system recommends movies using two approaches:

- **User-Based Collaborative Filtering**  
  Finds users with similar tastes and recommends movies they liked.

- **Item-Based Collaborative Filtering**  
  Finds movies similar to the ones a user has already liked.

---

## Technologies Used

- Python  
- Pandas  
- Scikit-learn  
- Streamlit  
- MovieLens Dataset  

---

## Model Evaluation

The model was evaluated using a train-test split.  
Performance was measured using **RMSE (Root Mean Squared Error)**.

**RMSE Score: 1.01**

This means the predicted ratings are on average about 1 rating point away from the actual ratings, which is reasonable for a basic collaborative filtering model.

---

## Features

- Simple web interface using Streamlit  
- Select user ID and get recommendations  
- Supports both user-based and item-based filtering  
- Filters out less popular movies  
- Includes model evaluation  

---

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
