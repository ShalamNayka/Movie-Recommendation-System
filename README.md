# Movie Recommendation System

A simple movie recommendation system built using collaborative filtering techniques. This project includes a Jupyter notebook for analysis and a Streamlit web UI for interactive recommendations.

## Features

- **Item-Based Collaborative Filtering**: Find movies similar to a movie you like
- **User-Based Collaborative Filtering**: Get personalized recommendations based on similar users
- Interactive web UI using Streamlit
- Jupyter notebook for data analysis and exploration

## Installation

1. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Jupyter Notebook

1. Open the Jupyter notebook:
```bash
jupyter notebook movie_recommendation_system.ipynb
```

2. Run all cells to:
   - Load and preprocess the data
   - Build the recommendation models
   - Test recommendations
   - Save the model for the UI

### Web UI (Streamlit)

1. Run the Streamlit app:
```bash
streamlit run app.py
```

2. The app will open in your browser where you can:
   - Select a movie to get similar movie recommendations (Item-Based)
   - Enter a User ID to get personalized recommendations (User-Based)

## Data Files

- `u.data`: User ratings data (tab-separated format: user_id, movie_id, rating, timestamp)
- `Movie_Id_Titles`: Movie ID to title mapping (CSV format)

## How It Works

### Item-Based Filtering
- Calculates cosine similarity between movies based on user ratings
- Recommends movies that are most similar to a selected movie

### User-Based Filtering
- Finds users with similar rating patterns
- Recommends movies that similar users rated highly but the target user hasn't seen

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- streamlit
- jupyter

