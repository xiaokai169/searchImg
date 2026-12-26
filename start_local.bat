@echo off
chcp 65001 >nul
cd /d "%~dp0"
start "Meilisearch Local" cmd /k ".meili-test\meilisearch.exe --db-path .meili-test\data.ms --http-addr 127.0.0.1:7700 --master-key localtestkey123456 --env production"
timeout /t 3 /nobreak >nul
set MEILI_URL=http://127.0.0.1:7700
set MEILI_MASTER_KEY=localtestkey123456
start "SearchImg Local" cmd /k "python app.py"
echo.
echo 已启动两个窗口: Meilisearch (7700) + Flask (5000)
echo 浏览器打开: http://127.0.0.1:5000/api/text_search?q=无人机
echo 图搜页面:   http://127.0.0.1:5000/
echo 停止: 直接关掉那两个黑色窗口 (或按 Ctrl+C)
pause
