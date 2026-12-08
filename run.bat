@echo off
chcp 65001 >nul
echo 智愈退单 · 商家端
echo 启动后访问 http://127.0.0.1:5180
echo 演示账号 laoban / yunying / kefu，密码均为 123456
echo 若已按 README 配好 .env（LLM_API_KEY），回答末尾会多一段模型润色的口播稿
set NO_PROXY=127.0.0.1,localhost
set no_proxy=127.0.0.1,localhost
python app.py
pause
