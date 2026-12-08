@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo 智愈退单 · 商家端
echo 启动后访问 http://127.0.0.1:5180
echo 演示账号 laoban / yunying / kefu，密码均为 123456
echo 若已按 README 配好 .env（LLM_API_KEY），回答末尾会多一段模型润色的口播稿
echo.

rem 优先用项目自带的虚拟环境：系统 Python 里往往没有 pandas
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

"%PY%" -c "import flask, pandas" >nul 2>&1
if errorlevel 1 (
  echo [缺少依赖] 没找到 flask / pandas。先执行一次：
  echo     python -m venv .venv
  echo     .venv\Scripts\python -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

set NO_PROXY=127.0.0.1,localhost
set no_proxy=127.0.0.1,localhost

if /I "%~1"=="prod" (
  set ZY_ENV=prod
  echo 生产模式：waitress 单进程多线程，日志带请求编号
  "%PY%" -m waitress --listen=127.0.0.1:5180 wsgi:app
) else (
  "%PY%" app.py
)

pause
