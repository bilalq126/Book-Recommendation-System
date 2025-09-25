"""
Configuration file for the Book Recommendation System
"""

# Data paths
DATA_PATH = "Data/"
BOOKS_FILE = "Books.csv"
RATINGS_FILE = "Ratings.csv"
USERS_FILE = "Users.csv"

# Model parameters
MIN_BOOK_RATINGS = 20  # Minimum ratings per book for collaborative filtering
MIN_USER_RATINGS = 20  # Minimum ratings per user for collaborative filtering
CONTENT_MAX_FEATURES = 5000  # Maximum features for TF-IDF vectorization
COLLABORATIVE_NEIGHBORS = 20  # Number of neighbors for collaborative filtering

# Display parameters
DEFAULT_RECOMMENDATIONS = 10  # Default number of recommendations to show
POPULAR_BOOKS_MIN_RATINGS = 50  # Minimum ratings for popular books
POPULAR_BOOKS_COUNT = 20  # Number of popular books to display

# Streamlit configuration
PAGE_TITLE = "📚 Book Recommendation System"
PAGE_ICON = "📚"
LAYOUT = "wide"

# Visualization parameters
CHART_HEIGHT = 400
CHART_COLOR_SCHEME = "viridis"

# Cache parameters
CACHE_TTL = 3600  # Cache time-to-live in seconds (1 hour)