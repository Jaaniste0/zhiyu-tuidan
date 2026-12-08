@echo off
chcp 65001 >nul
echo 智愈退单 · 商家端
echo 启动后访问 http://127.0.0.1:5180
echo 演示账号 laoban / yunying / kefu，密码均为 123456
set NO_PROXY=127.0.0.1,localhost
set no_proxy=127.0.0.1,localhost
python app.py
pause
