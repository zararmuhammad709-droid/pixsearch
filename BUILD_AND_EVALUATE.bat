@echo off
title PixSearch by Muhammad Zarar - build and evaluate
cd /d %~dp0
echo PixSearch by Muhammad Zarar - indexes ban rahe hain...
python build_index.py
python evaluate.py
echo Done. Ab RUN_PIXSEARCH.bat double-click karo.
pause
