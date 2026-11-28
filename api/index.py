import os
import sys

# Add parent directory to path so app.py and its assets can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app

# Vercel looks for the WSGI application variable
# app is exported
