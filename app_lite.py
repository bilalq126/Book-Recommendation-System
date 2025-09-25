import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import warnings
from scipy.sparse import csr_matrix
import plotly.express as px
import plotly.graph_objects as go
import requests
from PIL import Image
from io import BytesIO
from dataset_downloader import check_dataset_exists, show_dataset_manager

warnings.filterwarnings('ignore')

def load_image_from_url(url, fallback_image="https://via.placeholder.com/100x150/cccccc/666666?text=No+Image"):
    """Load image from URL with fallback"""
    try:
        if pd.isna(url) or not url.strip():
            return fallback_image
        
        # Clean the URL
        url = str(url).strip()
        if not url.startswith('http'):
            return fallback_image
            
        return url
    except Exception:
        return fallback_image

def get_best_image_url(book_row, preferred_size="Medium"):
    """Get the best available image URL for a book"""
    # Map size preference to column priority
    size_mapping = {
        "Small": ['Image_URL_S', 'Image_URL_M', 'Image_URL_L'],
        "Medium": ['Image_URL_M', 'Image_URL_L', 'Image_URL_S'],
        "Large": ['Image_URL_L', 'Image_URL_M', 'Image_URL_S']
    }
    
    image_columns = size_mapping.get(preferred_size, size_mapping["Medium"])
    
    for col in image_columns:
        if col in book_row and pd.notna(book_row[col]) and str(book_row[col]).strip():
            url = str(book_row[col]).strip()
            if url.startswith('http'):
                return url
    
    return "https://via.placeholder.com/100x150/cccccc/666666?text=No+Image"

def display_book_with_image(book_data, additional_info=None, use_columns=False, image_size="Medium"):
    """Display a book card with image"""
    title = book_data.get('Book_Title', 'Unknown Title')
    author = book_data.get('Book_Author', 'Unknown Author')
    year = book_data.get('Year_Of_Publication', 'Unknown Year')
    publisher = book_data.get('Publisher', 'Unknown Publisher')
    
    # Get the best image URL
    image_url = get_best_image_url(book_data, image_size)
    
    # Build additional info string
    info_str = ""
    if additional_info:
        for key, value in additional_info.items():
            if pd.notna(value):
                if isinstance(value, float):
                    info_str += f"<p><strong>{key}:</strong> {value:.2f}</p>"
                else:
                    info_str += f"<p><strong>{key}:</strong> {value}</p>"
    
    if use_columns:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.image(image_url, width=100, caption="")
        with col2:
            st.markdown(f"""
            <div>
                <h4 style="margin-top: 0;">{title}</h4>
                <p><strong>Author:</strong> {author}</p>
                <p><strong>Year:</strong> {year}</p>
                <p><strong>Publisher:</strong> {publisher}</p>
                {info_str}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="book-card">
            <img src="{image_url}" class="book-image" alt="Book Cover" onerror="this.src='https://via.placeholder.com/100x150/cccccc/666666?text=No+Image'">
            <div class="book-details">
                <h4>{title}</h4>
                <p><strong>Author:</strong> {author}</p>
                <p><strong>Year:</strong> {year}</p>
                <p><strong>Publisher:</strong> {publisher}</p>
                {info_str}
            </div>
        </div>
        """, unsafe_allow_html=True)

# Set page config
st.set_page_config(
    page_title="📚 Book Recommendation System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .book-card {
        background-color: #474747;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
        display: flex;
        align-items: flex-start;
        gap: 1rem;
    }
    .book-image {
        flex-shrink: 0;
        width: 100px;
        height: 150px;
        object-fit: cover;
        border-radius: 5px;
        border: 2px solid #ddd;
    }
    .book-details {
        flex-grow: 1;
    }
    .book-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data():
    """Load a sample of the data for faster processing"""
    try:
        # Load smaller samples for demo
        books_sample = pd.read_csv('Data/Books.csv', encoding='latin-1', nrows=10000, low_memory=False)
        ratings_sample = pd.read_csv('Data/Ratings.csv', encoding='latin-1', nrows=50000)
        users_sample = pd.read_csv('Data/Users.csv', encoding='latin-1', nrows=5000)
        
        # Clean column names
        for df in [books_sample, ratings_sample, users_sample]:
            df.columns = df.columns.str.replace('"', '').str.replace('-', '_')
        
        # Basic preprocessing
        books_sample = books_sample.dropna(subset=['ISBN'])
        books_sample['Year_Of_Publication'] = pd.to_numeric(books_sample['Year_Of_Publication'], errors='coerce')
        books_sample = books_sample[(books_sample['Year_Of_Publication'] >= 1900) & 
                                  (books_sample['Year_Of_Publication'] <= 2025)]
        
        # Filter ratings to only include valid ISBNs
        ratings_sample = ratings_sample[ratings_sample['ISBN'].isin(books_sample['ISBN'])]
        
        # Create content features
        books_sample['content'] = (
            books_sample['Book_Title'].fillna('') + ' ' +
            books_sample['Book_Author'].fillna('') + ' ' +
            books_sample['Publisher'].fillna('')
        ).str.lower()
        
        return books_sample, ratings_sample, users_sample
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None

def get_popular_books(books_df, ratings_df, n=20):
    """Get most popular books"""
    # Calculate popularity metrics
    book_stats = ratings_df.groupby('ISBN').agg({
        'Book_Rating': ['count', 'mean']
    }).round(2)
    
    book_stats.columns = ['rating_count', 'avg_rating']
    
    # Filter books with minimum ratings
    popular_books = book_stats[book_stats['rating_count'] >= 10]
    
    # Sort by weighted rating
    popular_books['weighted_rating'] = (
        popular_books['rating_count'] * popular_books['avg_rating']
    )
    
    popular_books = popular_books.sort_values('weighted_rating', ascending=False)
    
    # Merge with book details including image URLs
    image_cols = ['Image_URL_S', 'Image_URL_M', 'Image_URL_L']
    book_cols = ['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication', 'Publisher'] + image_cols
    popular_with_details = popular_books.merge(
        books_df[book_cols],
        on='ISBN',
        how='left'
    )
    
    return popular_with_details.head(n)

def content_based_recommendations(books_df, book_title, n=10):
    """Get content-based recommendations"""
    # Find the book
    book_match = books_df[
        books_df['Book_Title'].str.contains(book_title, case=False, na=False)
    ]
    
    if book_match.empty:
        return pd.DataFrame()
    
    # Create TF-IDF vectors
    tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(books_df['content'])
    
    # Get the index of the first match
    idx = book_match.index[0]
    
    # Calculate cosine similarity
    cosine_sim = cosine_similarity(tfidf_matrix[idx:idx+1], tfidf_matrix).flatten()
    
    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get top similar books (excluding the book itself)
    sim_indices = [i[0] for i in sim_scores[1:n+1]]
    
    # Include image URLs in recommendations
    image_cols = ['Image_URL_S', 'Image_URL_M', 'Image_URL_L']
    rec_cols = ['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication', 'Publisher'] + image_cols
    recommendations = books_df.iloc[sim_indices][rec_cols].copy()
    
    recommendations['similarity_score'] = [sim_scores[i+1][1] for i in range(n)]
    
    return recommendations

def collaborative_recommendations(ratings_df, books_df, user_id, n=10):
    """Get collaborative filtering recommendations"""
    # Create user-item matrix (simplified)
    user_item_matrix = ratings_df.pivot_table(
        index='User_ID', 
        columns='ISBN', 
        values='Book_Rating',
        fill_value=0
    )
    
    if user_id not in user_item_matrix.index:
        return pd.DataFrame()
    
    # Get user's ratings
    user_ratings = user_item_matrix.loc[user_id]
    
    # Find books user hasn't rated
    unrated_books = user_ratings[user_ratings == 0].index
    
    # Simple collaborative filtering: recommend books with highest average ratings
    # that the user hasn't rated yet
    book_avg_ratings = ratings_df[ratings_df['ISBN'].isin(unrated_books)].groupby('ISBN')['Book_Rating'].mean()
    top_books = book_avg_ratings.sort_values(ascending=False).head(n)
    
    # Get book details including image URLs
    image_cols = ['Image_URL_S', 'Image_URL_M', 'Image_URL_L']
    rec_cols = ['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication', 'Publisher'] + image_cols
    recommendations = books_df[books_df['ISBN'].isin(top_books.index)][rec_cols].copy()
    
    recommendations['predicted_rating'] = recommendations['ISBN'].map(top_books)
    
    return recommendations

def main():
    st.markdown('<h1 class="main-header">📚 Book Recommendation System</h1>', unsafe_allow_html=True)
    
    # Check if dataset exists
    if not check_dataset_exists():
        st.warning("📦 Dataset Setup Required")
        show_dataset_manager()
        return
    
    # Load data
    books_df, ratings_df, users_df = load_sample_data()
    
    if books_df is None:
        st.error("Failed to load data. Please check your data files.")
        st.info("Try using the Dataset Manager to re-download the files.")
        if st.button("🔄 Go to Dataset Manager"):
            if not check_dataset_exists():
                show_dataset_manager()
        return
    
    # Sidebar navigation
    st.sidebar.title("🎯 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Home", "Popular Books", "Content-Based Recommendations", 
         "Collaborative Filtering", "Book Cover Gallery", "Dataset Overview", "Dataset Manager"]
    )
    
    # Image size selector in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🖼️ Image Settings")
    image_size = st.sidebar.selectbox(
        "Cover Image Size:",
        ["Medium", "Large", "Small"],
        index=0,
        help="Choose the size of book cover images to display"
    )
    
    if page == "Home":
        st.markdown("## Welcome to the Book Recommendation System! 📚")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📚 Books (Sample)", f"{len(books_df):,}")
        
        with col2:
            st.metric("👥 Users (Sample)", f"{len(users_df):,}")
        
        with col3:
            st.metric("⭐ Ratings (Sample)", f"{len(ratings_df):,}")
        
        with col4:
            avg_rating = ratings_df[ratings_df['Book_Rating'] > 0]['Book_Rating'].mean()
            st.metric("📊 Avg Rating", f"{avg_rating:.2f}")
        
        st.markdown("---")
        
        st.markdown("""
        ### 🚀 Features:
        
        - **Popular Books**: Discover trending and highly-rated books with cover images
        - **Content-Based**: Find books similar to ones you love
        - **Collaborative Filtering**: Get recommendations based on similar users
        - **Book Cover Gallery**: Browse book covers and search by title/author
        - **Dataset Overview**: Explore the data structure
        
        ### 📝 How to Use:
        1. Navigate using the sidebar menu
        2. Explore different recommendation types
        3. Enter book titles or user IDs for personalized recommendations
        4. Use the image size selector in the sidebar to adjust cover sizes
        
        ### 🖼️ New: Book Cover Integration!
        - All recommendations now display book cover images
        - Choose from Small, Medium, or Large image sizes
        - Browse through book covers in the dedicated gallery
        
        **Note:** This demo uses a sample of the full dataset for faster processing.
        """)
    
    elif page == "Popular Books":
        st.markdown("## 🔥 Popular Books")
        
        popular_books = get_popular_books(books_df, ratings_df)
        
        if not popular_books.empty:
            st.markdown("### Top Rated Books")
            
            # Display books in a grid layout
            cols = st.columns(2)
            for idx, (_, book) in enumerate(popular_books.iterrows()):
                with cols[idx % 2]:
                    additional_info = {
                        'Average Rating': f"{book['avg_rating']:.2f} ⭐",
                        'Total Ratings': f"{book['rating_count']} ratings"
                    }
                    display_book_with_image(book, additional_info, image_size=image_size)
    
    elif page == "Content-Based Recommendations":
        st.markdown("## 📖 Content-Based Recommendations")
        
        st.markdown("""
        Content-based filtering recommends books similar to ones you've enjoyed 
        based on book features like title, author, and publisher.
        """)
        
        book_title = st.text_input("Enter a book title:", placeholder="e.g., Harry Potter")
        
        if book_title:
            with st.spinner("Finding similar books..."):
                recommendations = content_based_recommendations(books_df, book_title)
                
                if not recommendations.empty:
                    st.markdown(f"### 📚 Books similar to '{book_title}':")
                    
                    # Display recommendations in a grid
                    cols = st.columns(2)
                    for idx, (_, book) in enumerate(recommendations.iterrows()):
                        with cols[idx % 2]:
                            additional_info = {
                                'Similarity Score': f"{book['similarity_score']:.3f}"
                            }
                            display_book_with_image(book, additional_info, image_size=image_size)
                else:
                    st.warning("No similar books found. Try a different title.")
    
    elif page == "Collaborative Filtering":
        st.markdown("## 👥 Collaborative Filtering")
        
        st.markdown("""
        Collaborative filtering recommends books based on users with similar preferences.
        """)
        
        # Show available user IDs
        available_users = ratings_df['User_ID'].unique()
        st.markdown(f"**Available User IDs (Sample):** {len(available_users)} users")
        
        user_id = st.selectbox("Select User ID:", available_users[:50])  # Show first 50 users
        
        if st.button("Get Recommendations"):
            with st.spinner("Finding recommendations..."):
                recommendations = collaborative_recommendations(ratings_df, books_df, user_id)
                
                if not recommendations.empty:
                    st.markdown(f"### 📚 Recommendations for User {user_id}:")
                    
                    # Display recommendations in a grid
                    cols = st.columns(2)
                    for idx, (_, book) in enumerate(recommendations.iterrows()):
                        with cols[idx % 2]:
                            additional_info = {
                                'Predicted Rating': f"{book['predicted_rating']:.2f} ⭐"
                            }
                            display_book_with_image(book, additional_info, image_size=image_size)
                else:
                    st.warning("No recommendations found for this user.")
    
    elif page == "Book Cover Gallery":
        st.markdown("## 🖼️ Book Cover Gallery")
        
        st.markdown("""
        Explore book covers from our collection. You can search for specific books 
        or browse through random selections.
        """)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            search_query = st.text_input("Search books by title or author:", placeholder="e.g., Stephen King")
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)  # Add some spacing
            if st.button("🎲 Show Random Books"):
                search_query = ""
        
        # Filter books based on search
        if search_query:
            filtered_books = books_df[
                (books_df['Book_Title'].str.contains(search_query, case=False, na=False)) |
                (books_df['Book_Author'].str.contains(search_query, case=False, na=False))
            ].head(20)
        else:
            # Show random books
            filtered_books = books_df.sample(n=min(20, len(books_df)))
        
        if not filtered_books.empty:
            st.markdown(f"### 📚 Showing {len(filtered_books)} books")
            
            # Display in a responsive grid
            cols = st.columns(3)
            for idx, (_, book) in enumerate(filtered_books.iterrows()):
                with cols[idx % 3]:
                    # Create a more compact display for gallery view
                    image_url = get_best_image_url(book, image_size)
                    
                    st.markdown(f"""
                    <div style="text-align: center; margin-bottom: 2rem;">
                        <img src="{image_url}" style="width: 120px; height: 180px; object-fit: cover; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);" 
                             alt="Book Cover" onerror="this.src='https://via.placeholder.com/120x180/cccccc/666666?text=No+Image'">
                        <h5 style="margin: 0.5rem 0; font-size: 0.9rem;">{book['Book_Title'][:30]}{'...' if len(str(book['Book_Title'])) > 30 else ''}</h5>
                        <p style="margin: 0; font-size: 0.8rem; color: #666;">{book['Book_Author']}</p>
                        <p style="margin: 0; font-size: 0.7rem; color: #888;">{book['Year_Of_Publication']}</p>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No books found. Try a different search term.")
    
    elif page == "Dataset Overview":
        st.markdown("## 📊 Dataset Overview")
        
        tab1, tab2, tab3 = st.tabs(["📚 Books", "👥 Users", "⭐ Ratings"])
        
        with tab1:
            st.markdown("### Books Dataset (Sample)")
            st.write(f"**Shape:** {books_df.shape}")
            st.dataframe(books_df.head())
        
        with tab2:
            st.markdown("### Users Dataset (Sample)")
            st.write(f"**Shape:** {users_df.shape}")
            st.dataframe(users_df.head())
        
        with tab3:
            st.markdown("### Ratings Dataset (Sample)")
            st.write(f"**Shape:** {ratings_df.shape}")
            st.dataframe(ratings_df.head())
            
            # Rating distribution
            st.markdown("### Rating Distribution")
            rating_counts = ratings_df['Book_Rating'].value_counts().sort_index()
            
            fig = px.bar(
                x=rating_counts.index, 
                y=rating_counts.values,
                labels={'x': 'Rating', 'y': 'Count'},
                title='Distribution of Book Ratings (Sample)'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Dataset Manager":
        show_dataset_manager()

if __name__ == "__main__":
    main()