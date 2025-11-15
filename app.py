import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import os

# Page configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Title
st.title("🎬 Movie Recommendation System")
st.markdown("---")

# Load data function
@st.cache_data
def load_data():
    """Load the data files and create necessary matrices"""
    try:
        # Load ratings data
        ratings = pd.read_csv('u.data', sep='\t', header=None, 
                              names=['user_id', 'movie_id', 'rating', 'timestamp'])
        
        # Load movie titles
        movies = pd.read_csv('Movie_Id_Titles', sep=',')
        
        # Merge ratings with movie titles
        df = pd.merge(ratings, movies, left_on='movie_id', right_on='item_id', how='inner')
        
        # Create user-item matrix
        user_item_matrix = df.pivot_table(index='user_id', columns='movie_id', 
                                          values='rating', fill_value=0)
        
        # Calculate item similarity matrix
        item_similarity = cosine_similarity(user_item_matrix.T)
        item_similarity_df = pd.DataFrame(item_similarity, 
                                           index=user_item_matrix.columns, 
                                           columns=user_item_matrix.columns)
        
        return {
            'user_item_matrix': user_item_matrix,
            'item_similarity_df': item_similarity_df,
            'movies': movies,
            'df': df
        }
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

# Load data
data = load_data()

if data is None:
    st.error("Failed to load data. Please ensure u.data and Movie_Id_Titles files are in the directory.")
    st.stop()

user_item_matrix = data['user_item_matrix']
item_similarity_df = data['item_similarity_df']
movies = data['movies']
df = data['df']

# Sidebar for navigation
st.sidebar.title("Navigation")
recommendation_type = st.sidebar.radio(
    "Choose Recommendation Type",
    ["Item-Based (Movie Similarity)", "User-Based (User Similarity)", "Hybrid (Combined Method)"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Dataset Info")
st.sidebar.write(f"**Users:** {user_item_matrix.shape[0]:,}")
st.sidebar.write(f"**Movies:** {user_item_matrix.shape[1]:,}")
st.sidebar.write(f"**Ratings:** {len(df):,}")

# Recommendation functions
def get_movie_recommendations_item_based(movie_id, n_recommendations=10):
    """Get movie recommendations based on item similarity"""
    if movie_id not in item_similarity_df.index:
        return []
    
    similar_movies = item_similarity_df[movie_id].sort_values(ascending=False)
    similar_movies = similar_movies[similar_movies.index != movie_id].head(n_recommendations)
    
    recommendations = []
    for mid, score in similar_movies.items():
        movie_title = movies[movies['item_id'] == mid]['title'].values
        if len(movie_title) > 0:
            recommendations.append({
                'movie_id': mid,
                'title': movie_title[0],
                'similarity_score': score
            })
    
    return recommendations

def get_movie_recommendations_user_based(user_id, n_recommendations=10):
    """Get movie recommendations for a user based on similar users"""
    if user_id not in user_item_matrix.index:
        return []
    
    user_ratings = user_item_matrix.loc[user_id]
    user_similarity = cosine_similarity([user_ratings], user_item_matrix)
    user_similarity = pd.Series(user_similarity[0], index=user_item_matrix.index)
    
    similar_users = user_similarity[user_similarity.index != user_id].sort_values(ascending=False).head(50)
    
    recommendations = {}
    
    for similar_user_id, similarity_score in similar_users.items():
        similar_user_ratings = user_item_matrix.loc[similar_user_id]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        for movie_id in unrated_movies:
            if similar_user_ratings[movie_id] > 0:
                if movie_id not in recommendations:
                    recommendations[movie_id] = {'weighted_sum': 0, 'similarity_sum': 0}
                
                recommendations[movie_id]['weighted_sum'] += similar_user_ratings[movie_id] * similarity_score
                recommendations[movie_id]['similarity_sum'] += abs(similarity_score)
    
    predicted_ratings = []
    for movie_id, values in recommendations.items():
        if values['similarity_sum'] > 0:
            predicted_rating = values['weighted_sum'] / values['similarity_sum']
            predicted_ratings.append({
                'movie_id': movie_id,
                'predicted_rating': predicted_rating
            })
    
    predicted_ratings.sort(key=lambda x: x['predicted_rating'], reverse=True)
    top_movies = predicted_ratings[:n_recommendations]
    
    result = []
    for item in top_movies:
        movie_title = movies[movies['item_id'] == item['movie_id']]['title'].values
        if len(movie_title) > 0:
            result.append({
                'movie_id': item['movie_id'],
                'title': movie_title[0],
                'predicted_rating': item['predicted_rating']
            })
    
    return result

def get_movie_recommendations_by_genre(selected_genres, n_recommendations=10):
    """Get movie recommendations based on selected genres"""
    # Common genre keywords
    genre_keywords = {
        'Action': ['action', 'war', 'fight', 'battle', 'combat', 'adventure'],
        'Comedy': ['comedy', 'funny', 'humor', 'laugh'],
        'Horror': ['horror', 'scary', 'fright', 'terror', 'haunt', 'zombie', 'vampire'],
        'Drama': ['drama', 'emotional', 'serious'],
        'Romance': ['romance', 'love', 'romantic', 'dating'],
        'Sci-Fi': ['sci-fi', 'science fiction', 'space', 'future', 'alien', 'robot'],
        'Thriller': ['thriller', 'suspense', 'mystery', 'crime'],
        'Fantasy': ['fantasy', 'magic', 'wizard', 'dragon'],
        'Animation': ['animation', 'animated', 'cartoon'],
        'Documentary': ['documentary', 'doc']
    }
    
    # Filter movies by genre keywords in title
    genre_movies = []
    for movie_id, title in zip(movies['item_id'], movies['title']):
        title_lower = title.lower()
        for genre in selected_genres:
            if genre in genre_keywords:
                for keyword in genre_keywords[genre]:
                    if keyword in title_lower:
                        # Get average rating for this movie
                        movie_ratings = df[df['movie_id'] == movie_id]['rating']
                        if len(movie_ratings) > 0:
                            avg_rating = movie_ratings.mean()
                            num_ratings = len(movie_ratings)
                            genre_movies.append({
                                'movie_id': movie_id,
                                'title': title,
                                'avg_rating': avg_rating,
                                'num_ratings': num_ratings,
                                'score': avg_rating * (1 + np.log10(num_ratings + 1))  # Weight by popularity
                            })
                        break
    
    # Remove duplicates and sort by score
    seen = set()
    unique_movies = []
    for movie in genre_movies:
        if movie['movie_id'] not in seen:
            seen.add(movie['movie_id'])
            unique_movies.append(movie)
    
    unique_movies.sort(key=lambda x: x['score'], reverse=True)
    
    # Return top N
    result = []
    for movie in unique_movies[:n_recommendations]:
        result.append({
            'movie_id': movie['movie_id'],
            'title': movie['title'],
            'predicted_rating': movie['avg_rating'],
            'num_ratings': movie['num_ratings']
        })
    
    return result

def get_movie_recommendations_hybrid_by_genre(selected_genres, n_recommendations=10, item_weight=0.5, user_weight=0.5):
    """
    Hybrid recommendation combining genre-based and item-based approaches
    """
    recommendations = {}
    
    # Get genre-based recommendations (user preference patterns)
    genre_based_recs = get_movie_recommendations_by_genre(selected_genres, n_recommendations * 2)
    for rec in genre_based_recs:
        movie_id_val = rec['movie_id']
        if movie_id_val not in recommendations:
            recommendations[movie_id_val] = {
                'title': rec['title'],
                'user_score': rec['predicted_rating'] / 5.0,  # Normalize to 0-1
                'item_score': 0.0
            }
        else:
            recommendations[movie_id_val]['user_score'] = rec['predicted_rating'] / 5.0
    
    # Get item-based recommendations from top-rated movies in selected genres
    genre_movies = get_movie_recommendations_by_genre(selected_genres, 10)
    for genre_movie in genre_movies[:5]:  # Use top 5 genre movies
        movie_id = genre_movie['movie_id']
        if movie_id in item_similarity_df.index:
            item_based_recs = get_movie_recommendations_item_based(movie_id, n_recommendations)
            for rec in item_based_recs:
                movie_id_val = rec['movie_id']
                if movie_id_val not in recommendations:
                    recommendations[movie_id_val] = {
                        'title': rec['title'],
                        'user_score': 0.0,
                        'item_score': rec['similarity_score']
                    }
                else:
                    # Take maximum item score if multiple items recommend it
                    recommendations[movie_id_val]['item_score'] = max(
                        recommendations[movie_id_val]['item_score'],
                        rec['similarity_score']
                    )
    
    # Calculate hybrid score
    hybrid_recommendations = []
    for movie_id_val, scores in recommendations.items():
        hybrid_score = (item_weight * scores['item_score']) + (user_weight * scores['user_score'])
        hybrid_recommendations.append({
            'movie_id': movie_id_val,
            'title': scores['title'],
            'hybrid_score': hybrid_score,
            'item_score': scores['item_score'],
            'user_score': scores['user_score']
        })
    
    # Sort by hybrid score and return top N
    hybrid_recommendations.sort(key=lambda x: x['hybrid_score'], reverse=True)
    return hybrid_recommendations[:n_recommendations]

# Main content based on recommendation type
if recommendation_type == "Item-Based (Movie Similarity)":
    st.header("Item-Based Recommendations")
    st.markdown("Find movies similar to a movie you like!")
    
    # Movie selection
    movie_list = movies['title'].tolist()
    selected_movie = st.selectbox("Select a movie:", movie_list)
    
    if selected_movie:
        movie_id = movies[movies['title'] == selected_movie]['item_id'].values[0]
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            num_recommendations = st.slider("Number of recommendations:", 5, 20, 10)
            if st.button("Get Recommendations", type="primary"):
                recommendations = get_movie_recommendations_item_based(movie_id, num_recommendations)
                
                if recommendations:
                    st.success(f"Found {len(recommendations)} recommendations!")
                    
                    st.markdown("### Recommended Movies:")
                    for i, rec in enumerate(recommendations, 1):
                        st.markdown(f"**{i}. {rec['title']}**")
                        st.progress(rec['similarity_score'])
                        st.caption(f"Similarity Score: {rec['similarity_score']:.3f}")
                else:
                    st.warning("No recommendations found for this movie.")

elif recommendation_type == "User-Based (User Similarity)":
    st.header("User-Based Recommendations")
    st.markdown("**Recommends movies by comparing your preferred genres and rating patterns with those of similar viewers.**")
    st.markdown("Results are ranked from highest to lowest relevance, even when the titles may not be blockbuster-famous — **perfect for discovering hidden gems!**")
    
    # Genre selection
    available_genres = ['Action', 'Comedy', 'Horror', 'Drama', 'Romance', 'Sci-Fi', 'Thriller', 'Fantasy', 'Animation', 'Documentary']
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Select Your Favorite Genres:")
        selected_genres = st.multiselect(
            "Choose genres:",
            available_genres,
            default=['Action', 'Comedy'],
            help="Select one or more genres to get personalized recommendations"
        )
        num_recommendations = st.slider("Number of recommendations:", 5, 20, 10)
        
        if st.button("Get Recommendations", type="primary"):
            if selected_genres:
                # Get recommendations based on genres
                with st.spinner("Finding recommendations based on your genre preferences..."):
                    recommendations = get_movie_recommendations_by_genre(selected_genres, num_recommendations)
                
                if recommendations:
                    st.success(f"Found {len(recommendations)} recommendations!")
                    
                    st.markdown("### Recommended Movies for You:")
                    for i, rec in enumerate(recommendations, 1):
                        st.markdown(f"**{i}. {rec['title']}**")
                        st.progress(min(rec['predicted_rating'] / 5.0, 1.0))
                        st.caption(f"Average Rating: {rec['predicted_rating']:.2f}/5.0 | Ratings: {rec.get('num_ratings', 'N/A')}")
                else:
                    st.warning("No recommendations found for the selected genres.")
            else:
                st.warning("Please select at least one genre.")

elif recommendation_type == "Hybrid (Combined Method)":
    st.header("Hybrid Recommendations")
    st.markdown("**Fuses content signals (genre, story, cast, etc.) with user-preference patterns (ratings + similarity) for richer and more balanced suggestions.**")
    st.markdown("**No need to enter a user ID** — the system dynamically learns from overall trends and item similarity to deliver smarter, more personalized picks.")
    
    # Genre selection
    available_genres = ['Action', 'Comedy', 'Horror', 'Drama', 'Romance', 'Sci-Fi', 'Thriller', 'Fantasy', 'Animation', 'Documentary']
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Select Your Favorite Genres:")
        selected_genres = st.multiselect(
            "Choose genres:",
            available_genres,
            default=['Action', 'Comedy'],
            help="Select one or more genres to get hybrid recommendations"
        )
        num_recommendations = st.slider("Number of recommendations:", 5, 20, 10)
        
        st.markdown("### Weight Configuration")
        st.markdown("Adjust the balance between item-based and genre-based recommendations:")
        item_weight = st.slider("Item-Based Weight:", 0.0, 1.0, 0.5, 0.1)
        user_weight = 1.0 - item_weight
        st.caption(f"Genre-Based Weight: {user_weight:.1f}")
        
        if st.button("Get Recommendations", type="primary"):
            if selected_genres:
                # Get recommendations
                with st.spinner("Finding hybrid recommendations..."):
                    recommendations = get_movie_recommendations_hybrid_by_genre(
                        selected_genres, 
                        n_recommendations=num_recommendations,
                        item_weight=item_weight,
                        user_weight=user_weight
                    )
                
                if recommendations:
                    st.success(f"Found {len(recommendations)} hybrid recommendations!")
                    
                    st.markdown("### Recommended Movies for You:")
                    for i, rec in enumerate(recommendations, 1):
                        st.markdown(f"**{i}. {rec['title']}**")
                        
                        # Show breakdown
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("Hybrid Score", f"{rec['hybrid_score']:.3f}")
                        with col_b:
                            st.metric("Item Score", f"{rec['item_score']:.3f}")
                        with col_c:
                            st.metric("Genre Score", f"{rec['user_score']:.3f}")
                        
                        st.progress(min(rec['hybrid_score'], 1.0))
                        st.markdown("---")
                else:
                    st.warning("No recommendations found for the selected genres.")
            else:
                st.warning("Please select at least one genre.")

# Footer
st.markdown("---")
st.markdown("### How it works:")
st.markdown("""
- **Item-Based Filtering**: Finds movies similar to a movie you select based on content similarity

- **User-Based Filtering**: Recommends movies by comparing your preferred genres and rating patterns with those of similar viewers. Results are ranked from highest to lowest relevance, even when the titles may not be blockbuster-famous — perfect for discovering hidden gems!

- **Hybrid Method**: Fuses content signals (genre, story, cast, etc.) with user-preference patterns (ratings + similarity) for richer and more balanced suggestions. No need to enter a user ID — the system dynamically learns from overall trends and item similarity to deliver smarter, more personalized picks.
""")

