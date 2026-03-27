@echo off

:: Set the Miniconda path
set CONDA_PATH=%UserProfile%\miniconda3

:: Check if conda exists at the expected path
IF NOT EXIST "%CONDA_PATH%\Scripts\conda.exe" (
    echo "Conda is not found in your system. Please install Miniconda or Anaconda first."
    exit /b 1
)

:: Initialize conda for this session
call "%CONDA_PATH%\condabin\conda.bat" activate base

:: Create the environment
echo Creating the Conda environment 'EDU' with Python 3.10...
call conda create --name EDU python=3.10 -y



