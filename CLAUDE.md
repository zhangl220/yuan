# CLAUDE.md

本文件为在此仓库中工作的开发者/编码代理提供快速指引。项目为「型膳双擎 FitMind」Android APP + Flask API。

## 关键事实

- 当前产品形态：Vue 3 + Capacitor Android APP，通过 Hash Router 运行在 WebView；后端仍为 Flask。
- 旧版桌面网页、Jinja 模板、Vercel 配置和网站验收资料已移除，不要再恢复这些内容。
- 后端入口是 `app.py`；开发启动用 `start.py` 或 `run_backend_clean.py`，生产 WSGI 入口是 `wsgi.py`。
- 默认后端端口 `5001`，前端开发端口 `5173`。
- 仅支持 `mobile` 与 `mobile-debug` 两种 Vite 模式。
- 本地数据库位于 `instance/fitness_app.db`（不提交）；运行时业务/反馈数据位于 `runtime_data/`（不提交）。

## 常用命令

```powershell
# 后端
.venv\Scripts\python.exe start.py
.venv\Scripts\python.exe run_backend_clean.py

# 前端开发（mobile-debug）
cd frontend
npm run dev
npm run build:mobile
npm run android:sync

# 调试 APK
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_webapp_debug.ps1 -Offline
```

测试：

```powershell
.venv\Scripts\python.exe -X utf8 tests\test_frontend_regressions.py
$env:DATABASE_URL = 'sqlite:///:memory:'
.venv\Scripts\python.exe -X utf8 -m pytest tests -q --ignore=tests/test_ai_core.py
cd frontend; node --test
```

## 目录约定

- `app.py`：Flask 主应用，模型、认证与核心 API（单文件较大，修改时注意已有路由契约）。
- `backend/`：蓝图路由与配置。
- `frontend/src/`：APP 页面与逻辑；`mobile/` 为主页面，`views/` 为健康/社区/商业等页面。
- `frontend/examples/`：数字人和餐量模型入口，仍参与 `build:mobile` 构建。
- `frontend/android/`：Capacitor Android 工程，构建产物不入库。
- `data/assistant/`：智能小凯助手知识库，由 `app.py` 的 `_load_assistant_knowledge()` 读取。
- `data/foodwake-main/`：本地食物数据库，由 `app.py` 的 `FOOD_DB_FILE_CANDIDATES` 读取。
- `datasets/`：SVM 训练数据；`models/`：SVM 模型与指标。
- `release/android/`：调试 APK 与 `build-receipt.json`（不入库）。
- `docs/`：分类文档，索引见 `docs/README.md`。历史计划中的旧路径不代表当前布局。

## 注意

- 不要提交 `.env`、`instance/`、`runtime_data/`、签名/二维码或 Android 构建产物。
- 长耗时/阻塞操作只在用户明确要求时进行；运行测试使用内存数据库，避免污染本地数据。
- 修改资源路径后，请同时检查 `app.py`、`scripts/` 中的相对路径（部分代码以仓库根目录为工作目录）。
