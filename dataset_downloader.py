"""
Dataset downloader for Book Recommendation System
Downloads the Book-Crossing dataset from Kaggle using kagglehub
"""

import os
import shutil
import streamlit as st
import kagglehub
from pathlib import Path

def setup_data_directory():
    """Create Data directory if it doesn't exist"""
    data_dir = Path("Data")
    data_dir.mkdir(exist_ok=True)
    return data_dir

def check_dataset_exists():
    """Check if dataset files already exist"""
    data_dir = Path("Data")
    required_files = ["Books.csv", "Ratings.csv", "Users.csv"]
    
    if not data_dir.exists():
        return False
    
    for file in required_files:
        if not (data_dir / file).exists():
            return False
    
    return True

def get_dataset_info():
    """Get information about the dataset files"""
    data_dir = Path("Data")
    info = {}
    
    if data_dir.exists():
        for file in ["Books.csv", "Ratings.csv", "Users.csv"]:
            file_path = data_dir / file
            if file_path.exists():
                size_mb = file_path.stat().st_size / (1024 * 1024)
                info[file] = f"{size_mb:.1f} MB"
            else:
                info[file] = "Not found"
    
    return info

def download_dataset():
    """Download the Book-Crossing dataset from Kaggle"""
    try:
        with st.spinner("Downloading Book-Crossing dataset from Kaggle... This may take a few minutes."):
            # Download dataset using kagglehub
            path = kagglehub.dataset_download("arashnic/book-recommendation-dataset")
            st.success(f"Dataset downloaded to: {path}")
            
            # Create Data directory
            data_dir = setup_data_directory()
            
            # Copy files from download path to Data directory
            download_path = Path(path)
            file_mapping = {
                "Books.csv": "Books.csv",
                "Ratings.csv": "Ratings.csv", 
                "Users.csv": "Users.csv"
            }
            
            copied_files = []
            for source_file, dest_file in file_mapping.items():
                source_path = download_path / source_file
                dest_path = data_dir / dest_file
                
                if source_path.exists():
                    shutil.copy2(source_path, dest_path)
                    copied_files.append(dest_file)
                    st.info(f"✅ Copied {source_file} to Data/{dest_file}")
                else:
                    # Try to find the file with different casing or naming
                    for file in download_path.glob("*"):
                        if source_file.lower() in file.name.lower():
                            shutil.copy2(file, dest_path)
                            copied_files.append(dest_file)
                            st.info(f"✅ Copied {file.name} to Data/{dest_file}")
                            break
            
            if len(copied_files) == 3:
                st.success("🎉 All dataset files successfully downloaded and set up!")
                return True
            else:
                st.warning(f"⚠️ Only {len(copied_files)}/3 files were copied. Please check the download.")
                return False
                
    except Exception as e:
        st.error(f"❌ Error downloading dataset: {str(e)}")
        st.info("""
        **Troubleshooting:**
        1. Make sure you have a Kaggle account
        2. Install Kaggle CLI: `pip install kaggle`
        3. Set up Kaggle credentials (kaggle.json file)
        4. Or manually download from: https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset
        """)
        return False

def setup_kaggle_instructions():
    """Display instructions for setting up Kaggle credentials"""
    st.markdown("""
    ### 🔑 Kaggle Setup Instructions
    
    To download the dataset automatically, you need to set up Kaggle credentials:
    
    1. **Create a Kaggle account** at [kaggle.com](https://www.kaggle.com)
    
    2. **Generate API credentials:**
       - Go to Kaggle → Account → API → Create New Token
       - This downloads a `kaggle.json` file
    
    3. **Place the credentials file:**
       - **Windows:** `C:\\Users\\<username>\\.kaggle\\kaggle.json`
       - **Mac/Linux:** `~/.kaggle/kaggle.json`
    
    4. **Set permissions (Mac/Linux only):**
       ```bash
       chmod 600 ~/.kaggle/kaggle.json
       ```
    
    5. **Alternative:** Set environment variables:
       ```
       KAGGLE_USERNAME=<your-username>
       KAGGLE_KEY=<your-api-key>
       ```
    """)

def show_dataset_manager():
    """Show dataset management interface in Streamlit"""
    st.markdown("## 📦 Dataset Manager")
    
    # Check if dataset exists
    dataset_exists = check_dataset_exists()
    
    if dataset_exists:
        st.success("✅ Dataset files are available!")
        
        # Show dataset info
        info = get_dataset_info()
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Books.csv", info.get("Books.csv", "Not found"))
        with col2:
            st.metric("Ratings.csv", info.get("Ratings.csv", "Not found"))
        with col3:
            st.metric("Users.csv", info.get("Users.csv", "Not found"))
        
        # Option to re-download
        if st.button("🔄 Re-download Dataset"):
            if download_dataset():
                st.rerun()
    
    else:
        st.warning("⚠️ Dataset files not found!")
        st.info("The Book-Crossing dataset needs to be downloaded before using the recommendation system.")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            if st.button("📥 Download Dataset Automatically", type="primary"):
                if download_dataset():
                    st.rerun()
        
        with col2:
            if st.button("📋 Show Setup Instructions"):
                setup_kaggle_instructions()
        
        st.markdown("---")
        st.markdown("""
        ### 📂 Manual Download Option
        
        If automatic download doesn't work, you can:
        
        1. Download from [Kaggle Dataset Page](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)
        2. Extract the files
        3. Place `Books.csv`, `Ratings.csv`, and `Users.csv` in the `Data/` folder
        """)
    
    return dataset_exists