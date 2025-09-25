# 📚 Book Recommendation System

A comprehensive book recommendation system built with Python and Streamlit using the Book-Crossing dataset.

## ✨ Features

- **Multiple Recommendation Algorithms**:
  - Content-Based Filtering: Recommends books based on book features (title, author, publisher)
  - Collaborative Filtering: Recommends books based on user similarity
  - Hybrid Approach: Combines both methods for better recommendations
  - Popular Books: Shows trending and highly-rated books

- **Interactive Web Interface**:
  - User-friendly Streamlit dashboard
  - Multiple pages for different functionalities
  - Rich visualizations and data insights
  - Real-time recommendations

- **Book Cover Integration** 🖼️:
  - Display book cover images with all recommendations
  - Three image sizes: Small, Medium, Large
  - Book Cover Gallery for visual browsing
  - Search functionality by title/author

- **Data Analytics**:
  - Dataset overview and statistics
  - Publication trends over time
  - User behavior analysis
  - Rating distribution insights

- **Automatic Dataset Download** 📦:
  - Automatic download from Kaggle using kagglehub
  - No need to manually download large dataset files
  - Built-in dataset manager

## 📊 Dataset

The Book-Crossing dataset comprises 3 files:

- **Users.csv**: User demographics (User-ID, Location, Age)
- **Books.csv**: Book information (ISBN, Title, Author, Year, Publisher, Image URLs)
- **Ratings.csv**: User ratings (User-ID, ISBN, Book-Rating scale 0-10)

**Note**: The dataset files are automatically downloaded and are not included in this repository.

## 🚀 Quick Start

1. **Clone this repository**:
   ```bash
   git clone https://github.com/yourusername/book-recommendation-system.git
   cd book-recommendation-system
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Kaggle credentials** (for automatic dataset download):
   - Create account at [kaggle.com](https://www.kaggle.com)
   - Go to Account → API → Create New Token
   - Place `kaggle.json` in `~/.kaggle/` (Linux/Mac) or `C:\Users\<username>\.kaggle\` (Windows)

4. **Run the application**:
   ```bash
   streamlit run app_lite.py
   ```

5. **First-time setup**:
   - The app will detect missing dataset and show the Dataset Manager
   - Click "📥 Download Dataset Automatically" to get the Book-Crossing dataset
   - Wait for download and setup to complete

## 📋 Alternative Setup (Manual Download)

If automatic download doesn't work:

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)
2. Extract the files
3. Place `Books.csv`, `Ratings.csv`, and `Users.csv` in a `Data/` folder

## 🎯 Usage

1. **Access the application** at `http://localhost:8501`

2. **Navigate through different pages**:
   - **Home**: Overview and quick statistics
   - **Popular Books**: View trending books with cover images
   - **Content-Based**: Get recommendations based on book similarity
   - **Collaborative Filtering**: Get recommendations based on user similarity
   - **Book Cover Gallery**: Browse book covers visually
   - **Dataset Overview**: Explore the dataset structure
   - **Dataset Manager**: Download and manage dataset files

3. **Customize your experience**:
   - Use the sidebar to select image sizes (Small/Medium/Large)
   - Search for books by title or author
   - Explore random book selections

## How It Works

### Content-Based Filtering
- Uses TF-IDF vectorization on book features (title, author, publisher)
- Calculates cosine similarity between books
- Recommends books similar to user's input

### Collaborative Filtering
- Creates user-item matrix from ratings data
- Uses K-Nearest Neighbors to find similar users
- Recommends books liked by similar users

### Hybrid Approach
- Combines both content-based and collaborative methods
- Provides more diverse and accurate recommendations

## System Requirements

- Python 3.7+
- At least 4GB RAM (for handling large datasets)
- The dataset files can be quite large (Books.csv ~73MB, Ratings.csv ~22MB)

## Performance Optimizations

- Uses sparse matrices for memory efficiency
- Implements data caching with Streamlit
- Filters data to focus on books and users with sufficient ratings
- TruncatedSVD for dimensionality reduction when needed

## Future Enhancements

- Deep learning-based recommendations
- Real-time user preference learning
- Book cover image integration
- Social features and reviews
- Export recommendations functionality

## 🔧 Configuration

You can customize the system by modifying `config.py`:

- `MIN_BOOK_RATINGS`: Minimum ratings per book for collaborative filtering
- `MIN_USER_RATINGS`: Minimum ratings per user for collaborative filtering  
- `CONTENT_MAX_FEATURES`: Maximum features for TF-IDF vectorization
- `POPULAR_BOOKS_MIN_RATINGS`: Minimum ratings for popular books

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🐛 Troubleshooting

### Common Issues:

1. **Dataset Download Fails**:
   - Ensure Kaggle credentials are properly set up
   - Check internet connection
   - Use manual download as fallback

2. **Memory Issues**:
   - Use `app_lite.py` (recommended) instead of `app.py`
   - Reduce sample sizes in the configuration
   - Close other applications to free up memory

3. **Slow Performance**:
   - First run takes longer due to dataset download
   - Subsequent runs use cached data
   - Consider using smaller data samples

4. **Image Loading Issues**:
   - Some book cover URLs may be broken
   - Fallback placeholder images are used automatically
   - Internet connection required for cover images

## 📊 Dataset Information

- **Source**: [Book-Crossing Dataset on Kaggle](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)
- **Size**: ~100MB total (automatically downloaded)
- **Books**: ~271,000 books with metadata and cover images
- **Users**: ~278,000 users with demographics  
- **Ratings**: ~1,149,000 ratings (explicit and implicit)

## 🌟 Star History

If you find this project helpful, please consider giving it a star! ⭐

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Book-Crossing dataset by Cai-Nicolas Ziegler
- Streamlit team for the amazing framework
- Kaggle for hosting the dataset
- scikit-learn for machine learning algorithms