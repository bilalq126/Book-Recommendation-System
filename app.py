import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
import warnings
import pickle
import os
from scipy.sparse import csr_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter

warnings.filterwarnings('ignore')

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
    .sub-header {
        font-size: 1.5rem;
        color: #333;
        margin-bottom: 1rem;
    }
    .book-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
    }
    .metric-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

class BookRecommendationSystem:
    def __init__(self):
        self.books_df = None
        self.ratings_df = None
        self.users_df = None
        self.model_fitted = False
        self.content_model = None
        self.collaborative_model = None
        self.book_features = None
        self.user_item_matrix = None
        self.popular_books = None
        
    @st.cache_data
    def load_data(_self):
        """Load and preprocess data"""
        try:
            # Load datasets
            books_df = pd.read_csv('Data/Books.csv', encoding='latin-1', low_memory=False)
            ratings_df = pd.read_csv('Data/Ratings.csv', encoding='latin-1')
            users_df = pd.read_csv('Data/Users.csv', encoding='latin-1')
            
            # Clean column names
            books_df.columns = books_df.columns.str.replace('"', '').str.replace('-', '_')
            ratings_df.columns = ratings_df.columns.str.replace('"', '').str.replace('-', '_')
            users_df.columns = users_df.columns.str.replace('"', '').str.replace('-', '_')
            
            return books_df, ratings_df, users_df
            
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return None, None, None
    
    def preprocess_data(self, books_df, ratings_df, users_df):
        """Preprocess and clean the data"""
        # Clean books data
        books_df = books_df.dropna(subset=['ISBN'])
        books_df['Year_Of_Publication'] = pd.to_numeric(books_df['Year_Of_Publication'], errors='coerce')
        books_df = books_df[(books_df['Year_Of_Publication'] >= 1900) & 
                           (books_df['Year_Of_Publication'] <= 2025)]
        
        # Filter ratings to only include valid ISBNs
        ratings_df = ratings_df[ratings_df['ISBN'].isin(books_df['ISBN'])]
        
        # Remove implicit ratings (0) for collaborative filtering
        explicit_ratings = ratings_df[ratings_df['Book_Rating'] > 0]
        
        # Filter books and users with minimum interactions
        book_counts = explicit_ratings['ISBN'].value_counts()
        user_counts = explicit_ratings['User_ID'].value_counts()
        
        # Keep books with at least 20 ratings and users with at least 20 ratings
        popular_books = book_counts[book_counts >= 20].index
        active_users = user_counts[user_counts >= 20].index
        
        filtered_ratings = explicit_ratings[
            (explicit_ratings['ISBN'].isin(popular_books)) &
            (explicit_ratings['User_ID'].isin(active_users))
        ]
        
        # Create content features
        books_df['content'] = (
            books_df['Book_Title'].fillna('') + ' ' +
            books_df['Book_Author'].fillna('') + ' ' +
            books_df['Publisher'].fillna('')
        ).str.lower()
        
        self.books_df = books_df
        self.ratings_df = ratings_df
        self.users_df = users_df
        self.filtered_ratings = filtered_ratings
        
        return books_df, ratings_df, users_df, filtered_ratings
    
    def build_content_based_model(self):
        """Build content-based recommendation model"""
        if self.books_df is None:
            return None
            
        # Create TF-IDF vectors for book content
        tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
        tfidf_matrix = tfidf.fit_transform(self.books_df['content'])
        
        # Compute cosine similarity
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        self.content_model = {
            'tfidf_matrix': tfidf_matrix,
            'cosine_sim': cosine_sim,
            'tfidf_vectorizer': tfidf
        }
        
        return self.content_model
    
    def build_collaborative_model(self):
        """Build collaborative filtering model"""
        if not hasattr(self, 'filtered_ratings'):
            return None
            
        # Create user-item matrix
        user_item_matrix = self.filtered_ratings.pivot_table(
            index='User_ID', 
            columns='ISBN', 
            values='Book_Rating',
            fill_value=0
        )
        
        # Convert to sparse matrix for memory efficiency
        user_item_sparse = csr_matrix(user_item_matrix.values)
        
        # Use NearestNeighbors for collaborative filtering
        model = NearestNeighbors(n_neighbors=20, metric='cosine', algorithm='brute')
        model.fit(user_item_sparse)
        
        self.collaborative_model = {
            'model': model,
            'user_item_matrix': user_item_matrix,
            'user_item_sparse': user_item_sparse
        }
        
        self.user_item_matrix = user_item_matrix
        
        return self.collaborative_model
    
    def get_popular_books(self, n=20):
        """Get most popular books based on ratings"""
        if self.ratings_df is None:
            return pd.DataFrame()
            
        # Calculate popularity metrics
        book_stats = self.ratings_df.groupby('ISBN').agg({
            'Book_Rating': ['count', 'mean', 'sum']
        }).round(2)
        
        book_stats.columns = ['rating_count', 'avg_rating', 'total_rating']
        
        # Filter books with minimum ratings
        popular_books = book_stats[book_stats['rating_count'] >= 50]
        
        # Sort by weighted rating (count * average)
        popular_books['weighted_rating'] = (
            popular_books['rating_count'] * popular_books['avg_rating']
        )
        
        popular_books = popular_books.sort_values('weighted_rating', ascending=False)
        
        # Merge with book details
        popular_with_details = popular_books.merge(
            self.books_df[['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication', 'Publisher']],
            on='ISBN',
            how='left'
        )
        
        self.popular_books = popular_with_details.head(n)
        return self.popular_books
    
    def content_based_recommendations(self, book_title, n=10):
        """Get content-based recommendations"""
        if self.content_model is None:
            return pd.DataFrame()
            
        # Find the book
        book_match = self.books_df[
            self.books_df['Book_Title'].str.contains(book_title, case=False, na=False)
        ]
        
        if book_match.empty:
            return pd.DataFrame()
        
        # Get the index of the first match
        idx = book_match.index[0]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.content_model['cosine_sim'][idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top similar books (excluding the book itself)
        sim_indices = [i[0] for i in sim_scores[1:n+1]]
        
        recommendations = self.books_df.iloc[sim_indices][
            ['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication', 'Publisher']
        ].copy()
        
        recommendations['similarity_score'] = [sim_scores[i+1][1] for i in range(n)]
        
        return recommendations
    
    def collaborative_recommendations(self, user_id, n=10):
        """Get collaborative filtering recommendations"""
        if self.collaborative_model is None or user_id not in self.user_item_matrix.index:
            return pd.DataFrame()
        
        # Get user's rating vector
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        user_vector = self.collaborative_model['user_item_sparse'][user_idx]
        
        # Find similar users
        distances, indices = self.collaborative_model['model'].kneighbors(
            user_vector, n_neighbors=11
        )
        
        # Get recommendations based on similar users
        similar_users = [self.user_item_matrix.index[i] for i in indices.flatten()[1:]]
        
        # Books rated by similar users but not by target user
        user_books = set(self.user_item_matrix.columns[
            self.user_item_matrix.loc[user_id] > 0
        ])
        
        recommendations = {}
        for sim_user in similar_users:
            sim_user_books = self.user_item_matrix.loc[sim_user]
            for book, rating in sim_user_books.items():
                if rating > 0 and book not in user_books:
                    if book not in recommendations:
                        recommendations[book] = []
                    recommendations[book].append(rating)
        
        # Average ratings from similar users
        avg_recommendations = {
            book: np.mean(ratings) for book, ratings in recommendations.items()
        }
        
        # Sort by average rating
        sorted_recs = sorted(avg_recommendations.items(), key=lambda x: x[1], reverse=True)
        
        # Get book details
        recommended_isbns = [book for book, _ in sorted_recs[:n]]
        rec_books = self.books_df[self.books_df['ISBN'].isin(recommended_isbns)][
            ['ISBN', 'Book_Title', 'Book_Author', 'Year_Of_Publication', 'Publisher']
        ].copy()
        
        # Add predicted ratings
        isbn_to_rating = dict(sorted_recs[:n])
        rec_books['predicted_rating'] = rec_books['ISBN'].map(isbn_to_rating)
        rec_books = rec_books.sort_values('predicted_rating', ascending=False)
        
        return rec_books
    
    def hybrid_recommendations(self, user_id=None, book_title=None, n=10):
        """Combine content-based and collaborative recommendations"""
        recommendations = []
        
        if user_id and user_id in self.user_item_matrix.index:
            collab_recs = self.collaborative_recommendations(user_id, n//2)
            if not collab_recs.empty:
                collab_recs['rec_type'] = 'Collaborative'
                recommendations.append(collab_recs)
        
        if book_title:
            content_recs = self.content_based_recommendations(book_title, n//2)
            if not content_recs.empty:
                content_recs['rec_type'] = 'Content-based'
                recommendations.append(content_recs)
        
        if recommendations:
            hybrid_recs = pd.concat(recommendations, ignore_index=True)
            return hybrid_recs.head(n)
        
        return pd.DataFrame()

def main():
    st.markdown('<h1 class="main-header">📚 Book Recommendation System</h1>', unsafe_allow_html=True)
    
    # Initialize the recommendation system
    if 'rec_system' not in st.session_state:
        st.session_state.rec_system = BookRecommendationSystem()
    
    rec_system = st.session_state.rec_system
    
    # Sidebar
    st.sidebar.title("🎯 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Home", "Dataset Overview", "Popular Books", "Content-Based Recommendations", 
         "Collaborative Filtering", "Hybrid Recommendations", "Data Insights"]
    )
    
    # Load data if not already loaded
    if rec_system.books_df is None:
        with st.spinner("Loading dataset... This may take a moment."):
            books_df, ratings_df, users_df = rec_system.load_data()
            if books_df is not None:
                books_df, ratings_df, users_df, filtered_ratings = rec_system.preprocess_data(
                    books_df, ratings_df, users_df
                )
                st.success("✅ Data loaded successfully!")
            else:
                st.error("❌ Failed to load data. Please check your data files.")
                return
    
    # Build models if not already built
    if not rec_system.model_fitted:
        with st.spinner("Building recommendation models..."):
            rec_system.build_content_based_model()
            rec_system.build_collaborative_model()
            rec_system.get_popular_books()
            rec_system.model_fitted = True
            st.success("✅ Models built successfully!")
    
    # Page routing
    if page == "Home":
        show_home_page(rec_system)
    elif page == "Dataset Overview":
        show_dataset_overview(rec_system)
    elif page == "Popular Books":
        show_popular_books(rec_system)
    elif page == "Content-Based Recommendations":
        show_content_based_page(rec_system)
    elif page == "Collaborative Filtering":
        show_collaborative_page(rec_system)
    elif page == "Hybrid Recommendations":
        show_hybrid_page(rec_system)
    elif page == "Data Insights":
        show_insights_page(rec_system)

def show_home_page(rec_system):
    st.markdown("## Welcome to the Book Recommendation System! 📚")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Dataset Statistics</h3>
            <p>Explore comprehensive book data</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Smart Recommendations</h3>
            <p>Multiple recommendation algorithms</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📈 Data Insights</h3>
            <p>Visualizations and analytics</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Quick stats
    if rec_system.books_df is not None:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📚 Total Books", f"{len(rec_system.books_df):,}")
        
        with col2:
            st.metric("👥 Total Users", f"{len(rec_system.users_df):,}")
        
        with col3:
            st.metric("⭐ Total Ratings", f"{len(rec_system.ratings_df):,}")
        
        with col4:
            avg_rating = rec_system.ratings_df[rec_system.ratings_df['Book_Rating'] > 0]['Book_Rating'].mean()
            st.metric("📊 Avg Rating", f"{avg_rating:.2f}")
    
    st.markdown("---")
    
    st.markdown("""
    ### 🚀 Features:
    
    - **Popular Books**: Discover trending and highly-rated books
    - **Content-Based**: Find books similar to ones you love
    - **Collaborative Filtering**: Get recommendations based on similar users
    - **Hybrid Approach**: Best of both worlds
    - **Data Insights**: Explore patterns in reading preferences
    
    ### 📝 How to Use:
    1. Navigate using the sidebar menu
    2. Explore different recommendation types
    3. Enter book titles or user IDs for personalized recommendations
    4. Discover new books based on your preferences!
    """)

def show_dataset_overview(rec_system):
    st.markdown("## 📊 Dataset Overview")
    
    if rec_system.books_df is not None:
        tab1, tab2, tab3 = st.tabs(["📚 Books", "👥 Users", "⭐ Ratings"])
        
        with tab1:
            st.markdown("### Books Dataset")
            st.write(f"**Shape:** {rec_system.books_df.shape}")
            st.write("**Sample Data:**")
            st.dataframe(rec_system.books_df.head())
            
            st.write("**Column Information:**")
            st.write(rec_system.books_df.dtypes)
        
        with tab2:
            st.markdown("### Users Dataset")
            st.write(f"**Shape:** {rec_system.users_df.shape}")
            st.write("**Sample Data:**")
            st.dataframe(rec_system.users_df.head())
        
        with tab3:
            st.markdown("### Ratings Dataset")
            st.write(f"**Shape:** {rec_system.ratings_df.shape}")
            st.write("**Sample Data:**")
            st.dataframe(rec_system.ratings_df.head())
            
            # Rating distribution
            st.markdown("### Rating Distribution")
            rating_counts = rec_system.ratings_df['Book_Rating'].value_counts().sort_index()
            
            fig = px.bar(
                x=rating_counts.index, 
                y=rating_counts.values,
                labels={'x': 'Rating', 'y': 'Count'},
                title='Distribution of Book Ratings'
            )
            st.plotly_chart(fig, use_container_width=True)

def show_popular_books(rec_system):
    st.markdown("## 🔥 Popular Books")
    
    if rec_system.popular_books is not None:
        st.markdown("### Top Rated Books (Minimum 50 ratings)")
        
        for idx, book in rec_system.popular_books.iterrows():
            st.markdown(f"""
            <div class="book-card">
                <h4>{book['Book_Title']}</h4>
                <p><strong>Author:</strong> {book['Book_Author']}</p>
                <p><strong>Year:</strong> {book['Year_Of_Publication']}</p>
                <p><strong>Publisher:</strong> {book['Publisher']}</p>
                <p><strong>Average Rating:</strong> {book['avg_rating']:.2f} ⭐ 
                   ({book['rating_count']} ratings)</p>
            </div>
            """, unsafe_allow_html=True)
    
    else:
        st.error("Popular books data not available.")

def show_content_based_page(rec_system):
    st.markdown("## 📖 Content-Based Recommendations")
    
    st.markdown("""
    Content-based filtering recommends books similar to ones you've enjoyed based on 
    book features like title, author, and publisher.
    """)
    
    # Book search
    book_title = st.text_input("Enter a book title:", placeholder="e.g., Harry Potter")
    
    if book_title and rec_system.content_model is not None:
        recommendations = rec_system.content_based_recommendations(book_title, n=10)
        
        if not recommendations.empty:
            st.markdown(f"### 📚 Books similar to '{book_title}':")
            
            for idx, book in recommendations.iterrows():
                st.markdown(f"""
                <div class="book-card">
                    <h4>{book['Book_Title']}</h4>
                    <p><strong>Author:</strong> {book['Book_Author']}</p>
                    <p><strong>Year:</strong> {book['Year_Of_Publication']}</p>
                    <p><strong>Similarity Score:</strong> {book['similarity_score']:.3f}</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("No similar books found. Try a different title.")

def show_collaborative_page(rec_system):
    st.markdown("## 👥 Collaborative Filtering")
    
    st.markdown("""
    Collaborative filtering recommends books based on users with similar reading preferences.
    """)
    
    if rec_system.user_item_matrix is not None:
        # Show available user IDs
        available_users = rec_system.user_item_matrix.index.tolist()
        st.markdown(f"**Available User IDs:** {len(available_users)} users")
        
        # User input
        user_id = st.number_input(
            "Enter User ID:", 
            min_value=int(min(available_users)), 
            max_value=int(max(available_users)),
            value=int(available_users[0])
        )
        
        if st.button("Get Recommendations"):
            recommendations = rec_system.collaborative_recommendations(user_id, n=10)
            
            if not recommendations.empty:
                st.markdown(f"### 📚 Recommendations for User {user_id}:")
                
                for idx, book in recommendations.iterrows():
                    st.markdown(f"""
                    <div class="book-card">
                        <h4>{book['Book_Title']}</h4>
                        <p><strong>Author:</strong> {book['Book_Author']}</p>
                        <p><strong>Year:</strong> {book['Year_Of_Publication']}</p>
                        <p><strong>Predicted Rating:</strong> {book['predicted_rating']:.2f} ⭐</p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("No recommendations found for this user.")
    else:
        st.error("Collaborative filtering model not available.")

def show_hybrid_page(rec_system):
    st.markdown("## 🔄 Hybrid Recommendations")
    
    st.markdown("""
    Hybrid recommendations combine both content-based and collaborative filtering 
    for more diverse and accurate suggestions.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        user_id = st.number_input(
            "User ID (optional):", 
            min_value=0, 
            value=0,
            help="Leave as 0 if you don't want user-based recommendations"
        )
    
    with col2:
        book_title = st.text_input(
            "Book Title (optional):", 
            placeholder="e.g., The Great Gatsby"
        )
    
    if st.button("Get Hybrid Recommendations"):
        user_id_input = user_id if user_id > 0 else None
        book_title_input = book_title if book_title.strip() else None
        
        if user_id_input or book_title_input:
            recommendations = rec_system.hybrid_recommendations(
                user_id=user_id_input, 
                book_title=book_title_input, 
                n=15
            )
            
            if not recommendations.empty:
                st.markdown("### 🎯 Hybrid Recommendations:")
                
                # Group by recommendation type
                for rec_type in recommendations['rec_type'].unique():
                    type_recs = recommendations[recommendations['rec_type'] == rec_type]
                    
                    st.markdown(f"#### {rec_type} Recommendations:")
                    
                    for idx, book in type_recs.iterrows():
                        score_col = 'similarity_score' if 'similarity_score' in book else 'predicted_rating'
                        score = book.get(score_col, 'N/A')
                        
                        st.markdown(f"""
                        <div class="book-card">
                            <h4>{book['Book_Title']}</h4>
                            <p><strong>Author:</strong> {book['Book_Author']}</p>
                            <p><strong>Year:</strong> {book['Year_Of_Publication']}</p>
                            <p><strong>Score:</strong> {score}</p>
                            <p><strong>Type:</strong> {book['rec_type']}</p>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.warning("No recommendations found.")
        else:
            st.warning("Please provide either a User ID or Book Title.")

def show_insights_page(rec_system):
    st.markdown("## 📈 Data Insights")
    
    if rec_system.books_df is not None:
        tab1, tab2, tab3 = st.tabs(["📊 General Stats", "📚 Book Analysis", "👥 User Analysis"])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                # Publication year distribution
                year_data = rec_system.books_df['Year_Of_Publication'].dropna()
                year_counts = year_data.value_counts().sort_index()
                
                fig = px.line(
                    x=year_counts.index, 
                    y=year_counts.values,
                    title='Books Published Over Time'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Top publishers
                top_publishers = rec_system.books_df['Publisher'].value_counts().head(10)
                
                fig = px.bar(
                    x=top_publishers.values,
                    y=top_publishers.index,
                    orientation='h',
                    title='Top 10 Publishers'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            # Book statistics
            st.markdown("### 📚 Book Statistics")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Unique Authors", rec_system.books_df['Book_Author'].nunique())
            
            with col2:
                st.metric("Unique Publishers", rec_system.books_df['Publisher'].nunique())
            
            with col3:
                latest_year = rec_system.books_df['Year_Of_Publication'].max()
                st.metric("Latest Publication", int(latest_year) if pd.notna(latest_year) else "N/A")
            
            # Top authors
            st.markdown("### ✍️ Most Prolific Authors")
            top_authors = rec_system.books_df['Book_Author'].value_counts().head(15)
            
            fig = px.bar(
                x=top_authors.values,
                y=top_authors.index,
                orientation='h',
                title='Authors with Most Books'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            # User analysis
            if rec_system.ratings_df is not None:
                st.markdown("### 👥 User Rating Patterns")
                
                # Users by number of ratings
                user_rating_counts = rec_system.ratings_df['User_ID'].value_counts()
                
                fig = px.histogram(
                    x=user_rating_counts.values,
                    nbins=50,
                    title='Distribution of Ratings per User'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Most Active User", f"{user_rating_counts.max()} ratings")
                
                with col2:
                    st.metric("Avg Ratings per User", f"{user_rating_counts.mean():.1f}")

if __name__ == "__main__":
    main()