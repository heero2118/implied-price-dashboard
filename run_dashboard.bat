@echo off
REM Starts the implied price dashboard. Keys must already be set as Windows environment variables:
REM   APCA_API_KEY_ID and APCA_API_SECRET_KEY
cd /d "%~dp0"
python -m streamlit run app.py
