#!/usr/bin/env python3
"""
Setup script for Book Recommendation System
Handles installation and initial setup
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def check_kaggle_setup():
    """Check if Kaggle credentials are set up"""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if kaggle_json.exists():
        print("✅ Kaggle credentials found!")
        return True
    
    # Check environment variables
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        print("✅ Kaggle credentials found in environment variables!")
        return True
    
    print("⚠️ Kaggle credentials not found.")
    print("\nTo set up Kaggle credentials:")
    print("1. Create account at https://www.kaggle.com")
    print("2. Go to Account → API → Create New Token")
    print("3. Place kaggle.json in:", kaggle_dir)
    print("\nOr set environment variables:")
    print("   KAGGLE_USERNAME=<your-username>")
    print("   KAGGLE_KEY=<your-api-key>")
    
    return False

def main():
    print("🚀 Setting up Book Recommendation System...")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not Path("app_lite.py").exists():
        print("❌ Please run this script from the project root directory")
        return
    
    # Install requirements
    if not install_requirements():
        print("❌ Setup failed due to package installation error")
        return
    
    print("\n" + "=" * 50)
    
    # Check Kaggle setup
    kaggle_setup = check_kaggle_setup()
    
    print("\n" + "=" * 50)
    print("🎉 Setup complete!")
    
    if kaggle_setup:
        print("\n✅ You're all set! Run the application with:")
        print("   streamlit run app_lite.py")
        print("\n📊 The dataset will be downloaded automatically on first run.")
    else:
        print("\n⚠️ Set up Kaggle credentials for automatic dataset download.")
        print("   You can still run the app and download manually if needed:")
        print("   streamlit run app_lite.py")
    
    print("\n🌐 The app will be available at: http://localhost:8501")

if __name__ == "__main__":
    main()