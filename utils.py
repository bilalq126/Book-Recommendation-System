"""
Utility functions for the Book Recommendation System
"""

import pandas as pd
import numpy as np
import streamlit as st
from typing import List, Dict, Tuple, Optional
import re

def clean_text(text: str) -> str:
    """Clean and normalize text data"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)  # Remove punctuation
    text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
    return text.strip()

def safe_convert_year(year) -> Optional[int]:
    """Safely convert year to integer"""
    try:
        year_int = int(float(year))
        if 1800 <= year_int <= 2030:  # Reasonable year range
            return year_int
    except (ValueError, TypeError):
        pass
    return None

def calculate_weighted_rating(ratings_count: int, avg_rating: float, 
                            min_ratings: int = 10, global_avg: float = 5.0) -> float:
    """
    Calculate weighted rating using IMDB formula
    WR = (v/(v+m)) * R + (m/(v+m)) * C
    where:
    - WR = weighted rating
    - v = number of votes for the book
    - m = minimum votes required
    - R = average rating of the book
    - C = mean vote across the whole dataset
    """
    return (ratings_count / (ratings_count + min_ratings)) * avg_rating + \
           (min_ratings / (ratings_count + min_ratings)) * global_avg

def format_book_display(book_data: pd.Series) -> str:
    """Format book information for display"""
    title = book_data.get('Book_Title', 'Unknown Title')
    author = book_data.get('Book_Author', 'Unknown Author')
    year = book_data.get('Year_Of_Publication', 'Unknown Year')
    
    return f"**{title}** by {author} ({year})"

def get_book_stats(ratings_df: pd.DataFrame) -> Dict:
    """Calculate comprehensive book statistics"""
    stats = {}
    
    # Basic stats
    stats['total_ratings'] = len(ratings_df)
    stats['total_books'] = ratings_df['ISBN'].nunique()
    stats['total_users'] = ratings_df['User_ID'].nunique()
    
    # Rating distribution
    explicit_ratings = ratings_df[ratings_df['Book_Rating'] > 0]
    stats['explicit_ratings'] = len(explicit_ratings)
    stats['implicit_ratings'] = len(ratings_df) - len(explicit_ratings)
    
    if len(explicit_ratings) > 0:
        stats['avg_rating'] = explicit_ratings['Book_Rating'].mean()
        stats['rating_std'] = explicit_ratings['Book_Rating'].std()
        stats['rating_distribution'] = explicit_ratings['Book_Rating'].value_counts().to_dict()
    
    # User activity
    user_activity = ratings_df['User_ID'].value_counts()
    stats['avg_ratings_per_user'] = user_activity.mean()
    stats['most_active_user_ratings'] = user_activity.max()
    
    # Book popularity
    book_popularity = ratings_df['ISBN'].value_counts()
    stats['avg_ratings_per_book'] = book_popularity.mean()
    stats['most_rated_book_ratings'] = book_popularity.max()
    
    return stats

def filter_data_by_activity(ratings_df: pd.DataFrame, 
                          min_book_ratings: int = 20,
                          min_user_ratings: int = 20) -> pd.DataFrame:
    """Filter data to keep only active users and popular books"""
    
    # Count ratings per book and user
    book_counts = ratings_df['ISBN'].value_counts()
    user_counts = ratings_df['User_ID'].value_counts()
    
    # Filter books and users
    active_books = book_counts[book_counts >= min_book_ratings].index
    active_users = user_counts[user_counts >= min_user_ratings].index
    
    # Apply filters
    filtered_df = ratings_df[
        (ratings_df['ISBN'].isin(active_books)) &
        (ratings_df['User_ID'].isin(active_users))
    ].copy()
    
    return filtered_df

def create_user_item_matrix(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Create user-item matrix from ratings data"""
    return ratings_df.pivot_table(
        index='User_ID',
        columns='ISBN',
        values='Book_Rating',
        fill_value=0
    )

def search_books(books_df: pd.DataFrame, query: str, 
                search_fields: List[str] = ['Book_Title', 'Book_Author']) -> pd.DataFrame:
    """Search books by title, author, or other fields"""
    if not query.strip():
        return pd.DataFrame()
    
    query = query.lower()
    mask = pd.Series(False, index=books_df.index)
    
    for field in search_fields:
        if field in books_df.columns:
            field_mask = books_df[field].str.lower().str.contains(query, na=False, regex=False)
            mask = mask | field_mask
    
    return books_df[mask]

def get_top_books_by_genre(books_df: pd.DataFrame, ratings_df: pd.DataFrame,
                          genre_keyword: str, n: int = 10) -> pd.DataFrame:
    """Get top books containing a genre keyword"""
    # Search for books with genre keyword
    genre_books = search_books(books_df, genre_keyword, ['Book_Title', 'Book_Author'])
    
    if genre_books.empty:
        return pd.DataFrame()
    
    # Get ratings for these books
    genre_ratings = ratings_df[ratings_df['ISBN'].isin(genre_books['ISBN'])]
    
    # Calculate book statistics
    book_stats = genre_ratings.groupby('ISBN').agg({
        'Book_Rating': ['count', 'mean']
    }).round(2)
    book_stats.columns = ['rating_count', 'avg_rating']
    
    # Filter books with minimum ratings and sort
    popular_genre_books = book_stats[book_stats['rating_count'] >= 5]
    popular_genre_books = popular_genre_books.sort_values('avg_rating', ascending=False)
    
    # Merge with book details
    result = popular_genre_books.merge(
        genre_books[['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication']],
        on='ISBN',
        how='left'
    )
    
    return result.head(n)

@st.cache_data
def load_and_preprocess_data(books_path: str, ratings_path: str, users_path: str) -> Tuple:
    """Load and preprocess all data files"""
    try:
        # Load data
        books_df = pd.read_csv(books_path, encoding='latin-1', low_memory=False)
        ratings_df = pd.read_csv(ratings_path, encoding='latin-1')
        users_df = pd.read_csv(users_path, encoding='latin-1')
        
        # Clean column names
        for df in [books_df, ratings_df, users_df]:
            df.columns = df.columns.str.replace('"', '').str.replace('-', '_')
        
        # Basic preprocessing
        books_df = books_df.dropna(subset=['ISBN'])
        books_df['Year_Of_Publication'] = books_df['Year_Of_Publication'].apply(safe_convert_year)
        books_df = books_df.dropna(subset=['Year_Of_Publication'])
        
        # Create content feature
        books_df['content'] = (
            books_df['Book_Title'].fillna('').apply(clean_text) + ' ' +
            books_df['Book_Author'].fillna('').apply(clean_text) + ' ' +
            books_df['Publisher'].fillna('').apply(clean_text)
        )
        
        return books_df, ratings_df, users_df
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None

def display_book_card(book_data: pd.Series, additional_info: Dict = None) -> None:
    """Display a formatted book card"""
    title = book_data.get('Book_Title', 'Unknown Title')
    author = book_data.get('Book_Author', 'Unknown Author')
    year = book_data.get('Year_Of_Publication', 'Unknown Year')
    publisher = book_data.get('Publisher', 'Unknown Publisher')
    
    # Build additional info string
    info_str = ""
    if additional_info:
        for key, value in additional_info.items():
            if pd.notna(value):
                if isinstance(value, float):
                    info_str += f"<p><strong>{key}:</strong> {value:.2f}</p>"
                else:
                    info_str += f"<p><strong>{key}:</strong> {value}</p>"
    
    st.markdown(f"""
    <div class="book-card">
        <h4>{title}</h4>
        <p><strong>Author:</strong> {author}</p>
        <p><strong>Year:</strong> {year}</p>
        <p><strong>Publisher:</strong> {publisher}</p>
        {info_str}
    </div>
    """, unsafe_allow_html=True)

def validate_user_input(user_id: int, available_users: List[int]) -> bool:
    """Validate if user ID exists in the dataset"""
    return user_id in available_users

def get_random_book_sample(books_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Get random sample of books for exploration"""
    return books_df.sample(n=min(n, len(books_df)))

def export_recommendations(recommendations_df: pd.DataFrame, filename: str = "recommendations.csv"):
    """Export recommendations to CSV"""
    try:
        recommendations_df.to_csv(filename, index=False)
        return True
    except Exception as e:
        st.error(f"Error exporting recommendations: {str(e)}")
        return False