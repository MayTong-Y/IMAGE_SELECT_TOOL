@echo off
REM ========================================
REM Cell Image Quality Analyzer - Startup Script
REM ========================================
REM Function: Auto-detect and create virtual environment, launch Streamlit app
REM Author: AI Assistant
REM Version: v1.0.0
REM ========================================

REM Change to script directory (ensures correct path regardless of folder location)
cd /d "%~dp0"

echo ========================================
echo   Cell Image Quality Analyzer v1.0.0
echo ========================================
echo.

REM Check if system Python exists
set PYTHON_PATH=E:\Miniconda3\python.exe
if not exist "%PYTHON_PATH%" (
    echo ERROR: System Python not found
    echo.
    echo Please install Python first, then modify PYTHON_PATH in this script
    echo Current configured path: %PYTHON_PATH%
    echo.
    pause
    exit /b 1
)

echo System Python found: %PYTHON_PATH%
echo.

REM Check if virtual environment already exists
set VENV_PATH=venv_dist
if exist "%VENV_PATH%\Scripts\activate.bat" (
    echo Virtual environment exists, launching...
    echo.
    
    REM Activate virtual environment
    call "%VENV_PATH%\Scripts\activate.bat"
    
    REM Launch app directly (skip installation, achieve fast startup)
    echo Launching application...
    echo.
    
    REM Launch Streamlit app
    streamlit run streamlit_app.py
    
) else (
    echo Virtual environment does not exist, creating...
    echo.
    
    REM Create virtual environment
    echo [1/4] Creating virtual environment...
    "%PYTHON_PATH%" -m venv "%VENV_PATH%"
    
    if errorlevel 1 (
        echo Failed to create virtual environment
        echo.
        pause
        exit /b 1
    )
    
    echo Virtual environment created successfully
    echo.
    
    REM Activate virtual environment
    echo [2/4] Activating virtual environment...
    call "%VENV_PATH%\Scripts\activate.bat"
    
    echo Virtual environment activated
    echo.
    
    REM Upgrade pip
    echo [3/4] Upgrading pip...
    python -m pip install --upgrade pip
    
    if errorlevel 1 (
        echo pip upgrade failed, but continuing with dependency installation...
    )
    
    echo pip upgrade completed
    echo.
    
    REM Install dependencies
    echo [4/4] Installing dependencies...
    echo.
    echo Initializing environment, this may take a few minutes...
    echo Please wait patiently, do not close the window...
    echo.
    
    pip install -r requirements.txt
    
    if errorlevel 1 (
        echo.
        echo Dependency installation failed
        echo.
        pause
        exit /b 1
    )
    
    echo.
    echo All dependencies installed successfully
    echo.
    echo ========================================
    echo   Environment initialization complete!
    echo ========================================
    echo.
    echo Next launch will enter app directly (no reinstallation needed)
    echo.
    
    REM Launch Streamlit app
    echo Launching application...
    echo.
    
    streamlit run streamlit_app.py
)

REM If app exits abnormally, pause window
if errorlevel 1 (
    echo.
    echo ========================================
    echo   Application exited abnormally
    echo ========================================
    echo.
    pause
)
