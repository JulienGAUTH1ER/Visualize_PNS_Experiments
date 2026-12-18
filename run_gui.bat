@echo off
rem Starts the PNS GUI of this folder and opens it in the browser. Close this window (or Ctrl+C) to stop it.
rem Settings: config.yaml, overridden by config.local.yaml in the same folder (e.g. paths.data_root).
setlocal
cd /d "%~dp0"
call :find_conda || goto :eof
call "%CONDA_ROOT%\Scripts\activate.bat" pns_glm || (
    echo The conda environment pns_glm does not exist yet: create it with  conda env create -f environment.yml
    pause & goto :eof
)
start "" http://127.0.0.1:8050
python -m pns_glm.cli gui --config "%~dp0config.yaml"
pause
goto :eof

:find_conda
for %%D in ("%CONDA_ROOT%" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
    if exist "%%~D\Scripts\activate.bat" ( set "CONDA_ROOT=%%~D" & exit /b 0 )
)
echo Anaconda or Miniconda was not found. Install it, or set CONDA_ROOT to its folder (e.g. set CONDA_ROOT=C:\anaconda3).
pause
exit /b 1
