@echo off
chcp 65001 >nul
title MiniMax H3 零 NCCL 双卡 Tela 一键启动器
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tela_launcher.ps1"
echo.
pause
