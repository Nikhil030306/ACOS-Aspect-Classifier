@echo off
title ACOS Aspect-Target Classifier Prototype
cd /d "%~dp0"
echo Starting Streamlit Prototype...
start "" http://localhost:8501
python -m streamlit run app.py
pause
