# 📋 Setup Guide for Book Recommendation System

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**
   
   For full version (requires more memory):
   ```bash
   streamlit run app.py
   ```
   
   For lite version (recommended for large datasets):
   ```bash
   streamlit run app_lite.py
   ```
   
   Or use the batch file:
   ```bash
   run_app.bat
   ```

## File Structure

```
Book Recommendation System/
├── Data/
│   ├── Books.csv          # Book information
│   ├── Ratings.csv        # User ratings
│   └── Users.csv          # User demographics
├── app.py                 # Full featured application
├── app_lite.py           # Memory-efficient version
├── utils.py              # Helper functions
├── config.py             # Configuration settings
├── requirements.txt      # Python dependencies
├── run_app.bat          # Windows launcher
├── README.md            # Detailed documentation
└── setup_guide.md       # This file
```

## Application Features

### 1. Home Page
- Dataset statistics and overview
- Quick metrics display
- Feature introduction

### 2. Popular Books
- Most highly rated books
- Minimum rating threshold filtering
- Weighted rating calculation

### 3. Content-Based Recommendations
- Based on book features (title, author, publisher)
- TF-IDF vectorization
- Cosine similarity matching

### 4. Collaborative Filtering
- User-based recommendations
- K-Nearest Neighbors algorithm
- Similarity-based matching

### 5. Hybrid Approach (Full version only)
- Combines content-based and collaborative methods
- More accurate recommendations
- Diverse suggestion pool

### 6. Data Insights
- Publication trends over time
- Author and publisher statistics
- User behavior analysis
- Interactive visualizations

## Performance Considerations

### For Large Datasets (>50MB files):
- Use `app_lite.py` which samples the data
- Increase system RAM if possible
- Consider data preprocessing to reduce size

### Memory Optimization Tips:
1. Reduce `MIN_BOOK_RATINGS` and `MIN_USER_RATINGS` in config.py
2. Lower `CONTENT_MAX_FEATURES` for TF-IDF
3. Use fewer `COLLABORATIVE_NEIGHBORS`

## Troubleshooting

### Common Issues:

1. **Memory Error**
   - Use app_lite.py instead of app.py
   - Reduce dataset size by filtering
   - Close other applications

2. **File Not Found**
   - Ensure data files are in the Data/ folder
   - Check file names match exactly
   - Verify file encoding (should be latin-1)

3. **Slow Loading**
   - First run always takes longer due to data processing
   - Subsequent runs use Streamlit caching
   - Consider using smaller data samples

4. **No Recommendations**
   - Check if user ID exists in dataset
   - Verify book title spelling
   - Ensure minimum rating thresholds are met

### Performance Benchmarks:
- **Full Dataset**: 4+ GB RAM recommended
- **Sample Dataset**: 2+ GB RAM sufficient
- **Load Time**: 30 seconds - 2 minutes (first run)
- **Recommendation Time**: 1-5 seconds

## Customization

### Modify Recommendations:
- Edit `config.py` for algorithm parameters
- Adjust filtering thresholds
- Change display count defaults

### Add New Features:
- Extend the main application class
- Add new pages in the navigation
- Include additional visualization

### Data Sources:
- Currently supports Book-Crossing dataset
- Can be adapted for other book datasets
- Requires ISBN, ratings, and metadata

## Browser Compatibility

Tested on:
- Chrome (recommended)
- Firefox
- Edge
- Safari

## System Requirements

**Minimum:**
- Python 3.7+
- 2GB RAM
- 1GB free disk space

**Recommended:**
- Python 3.8+
- 4GB+ RAM
- 2GB+ free disk space
- SSD storage for faster I/O

## Next Steps

1. Run the application and explore features
2. Try different book titles and user IDs
3. Analyze the data insights
4. Customize parameters in config.py
5. Extend with additional features

## Support

For issues or questions:
1. Check this setup guide
2. Review the main README.md
3. Verify data file integrity
4. Test with app_lite.py first