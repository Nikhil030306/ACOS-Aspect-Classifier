@echo off
title ACOS Aspect-Target Classifier Prototype
cd /d "%~dp0"
echo Starting Streamlit Prototype...
python -m streamlit run app.py
pause
