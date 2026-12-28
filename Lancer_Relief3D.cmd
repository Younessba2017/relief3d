@echo off
title Relief3D
cd /d "%~dp0"
python -I src\servir_demo.py
if errorlevel 1 pause
