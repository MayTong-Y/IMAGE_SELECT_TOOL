@echo off
echo ================================================================================
echo Cell Image Quality Analysis Tool - Launching
echo ================================================================================
echo.
echo Starting Web Interface...
echo.
echo Browser will open automatically. If not, please visit:
echo http://localhost:8501
echo.
echo To stop the application, close this window or press Ctrl+C
echo ================================================================================
echo.

REM 使用 cell_env 环境的 streamlit
"E:\Miniconda3\envs\cell_env\Scripts\streamlit.exe" run streamlit_app.py

pause
