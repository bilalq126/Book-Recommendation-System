# 🚀 Deployment Guide

This guide will help you deploy the Book Recommendation System to various platforms.

## 📋 Pre-deployment Checklist

- [ ] All code is committed to your repository
- [ ] `.gitignore` excludes dataset files and sensitive information
- [ ] `requirements.txt` is up to date
- [ ] README.md has clear setup instructions
- [ ] Kaggle dataset download is implemented

## 🌐 GitHub Repository Setup

### 1. Create Repository

```bash
# Initialize git repository
git init

# Add all files
git add .

# Commit changes
git commit -m "Initial commit: Book Recommendation System with automatic dataset download"

# Add remote origin (replace with your GitHub repo URL)
git remote add origin https://github.com/yourusername/book-recommendation-system.git

# Push to GitHub
git push -u origin main
```

### 2. Repository Structure

```
book-recommendation-system/
├── .gitignore                 # Excludes dataset and cache files
├── README.md                  # Main documentation
├── requirements.txt           # Python dependencies
├── setup.py                   # Setup script
├── run_app.bat               # Windows launcher
├── app_lite.py               # Main application (lite version)
├── app.py                    # Full application
├── dataset_downloader.py     # Kaggle dataset downloader
├── utils.py                  # Helper functions
├── config.py                 # Configuration settings
└── setup_guide.md           # Setup instructions
```

## ☁️ Cloud Deployment Options

### Streamlit Cloud (Recommended)

1. **Push to GitHub** (public repository required)

2. **Visit** [share.streamlit.io](https://share.streamlit.io)

3. **Deploy** by connecting your GitHub repository

4. **Set environment variables** (if needed):
   - `KAGGLE_USERNAME=your_username`
   - `KAGGLE_KEY=your_api_key`

5. **App URL** will be: `https://yourusername-repo-name-app-lite-py.streamlit.app`

### Heroku

1. **Create `Procfile`**:
   ```
   web: sh setup.sh && streamlit run app_lite.py --server.port=$PORT --server.address=0.0.0.0
   ```

2. **Create `setup.sh`**:
   ```bash
   mkdir -p ~/.streamlit/
   echo "\
   [general]\n\
   email = \"your-email@domain.com\"\n\
   " > ~/.streamlit/credentials.toml
   echo "\
   [server]\n\
   headless = true\n\
   enableCORS=false\n\
   port = $PORT\n\
   " > ~/.streamlit/config.toml
   ```

3. **Deploy**:
   ```bash
   heroku create your-app-name
   heroku config:set KAGGLE_USERNAME=your_username
   heroku config:set KAGGLE_KEY=your_api_key
   git push heroku main
   ```

### Google Cloud Platform

1. **Create `app.yaml`**:
   ```yaml
   runtime: python39
   env_variables:
     KAGGLE_USERNAME: "your_username"
     KAGGLE_KEY: "your_api_key"
   ```

2. **Deploy**:
   ```bash
   gcloud app deploy
   ```

## 🔧 Environment Variables

For cloud deployments, set these environment variables:

- `KAGGLE_USERNAME`: Your Kaggle username
- `KAGGLE_KEY`: Your Kaggle API key

## 📊 Dataset Considerations

### Automatic Download
- Dataset is downloaded on first run (~100MB total)
- Files are cached after first download
- No dataset files are stored in the repository

### Manual Upload (Alternative)
If automatic download fails, users can:
1. Download from Kaggle manually
2. Upload to cloud storage (AWS S3, Google Cloud Storage)
3. Update `dataset_downloader.py` to fetch from your storage

## 🔒 Security Notes

- Never commit `kaggle.json` or API keys to the repository
- Use environment variables for sensitive information
- The `.gitignore` file protects against accidental commits

## 📱 Mobile Responsiveness

The application is optimized for:
- Desktop browsers
- Tablet devices
- Mobile phones (responsive grid layouts)

## 🎯 Performance Optimization

For better performance on cloud platforms:
- App uses data sampling for faster loading
- Images are loaded lazily
- Caching is implemented for repeated operations

## 🐛 Troubleshooting

### Common Issues:

1. **Dataset Download Fails**
   - Check Kaggle credentials
   - Verify internet connection
   - Use manual download as fallback

2. **Memory Errors**
   - Use `app_lite.py` instead of `app.py`
   - Reduce sample sizes in configuration

3. **Slow Loading**
   - First run is always slower (dataset download)
   - Subsequent runs use cached data

## 📞 Support

If you encounter issues:
1. Check the troubleshooting section
2. Review setup instructions
3. Open an issue on GitHub

## 🎉 Success Metrics

After deployment, users should be able to:
- [ ] Access the application via URL
- [ ] Download dataset automatically
- [ ] Get book recommendations
- [ ] View book cover images
- [ ] Navigate all pages without errors