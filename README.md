# 型膳双擎 FitMind

型膳双擎 FitMind 是一个面向大学生和轻健身人群的 Android 健康应用，围绕“运动识别、饮食推荐、数据复盘”构建健康行为闭环。项目融合 MediaPipe 姿态关键点检测、SVM 动作分类、姿态规则评分引擎、Neo4j 知识图谱推荐与可视化健康分析。

当前仓库只保留软件相关资产：Android APP（Vue 3 + Capacitor）、共享 Flask API、模型与训练数据、测试、部署脚本和开发文档。旧版桌面网站、Jinja 页面、竞赛展示稿、PPT 与界面样稿等非软件资料已移除。

## 核心功能

1. **AI 运动识别**：基于 MediaPipe Pose 获取 33 个人体关键点，通过 SVM 模型完成动作类别判别，再结合动作阶段规则、角度阈值和稳定性检查完成计数、质量评分和纠错反馈。
2. **饮食智能推荐**：使用食物营养数据和 Neo4j 图数据库表达“食材、营养素、训练目标、恢复策略”之间的关系，支持训练后补给建议。
3. **健康数据闭环**：训练记录、热量收支、体重变化和打卡热力图统一沉淀到 APP。
4. **端云协同**：姿态识别与交互在 Android WebView 内运行，账号、记录、AI 分析与知识图谱由 Flask API 提供。
5. **可离线资源**：MediaPipe 模型、WASM、Three.js 数字人、课程封面和助手语音随 APP 打包。

## 技术栈

### APP

- Vue 3 + `<script setup>`
- Vue Router Hash Router
- Vite
- Capacitor Android
- ECharts
- MediaPipe Web SDK
- Three.js

### 后端

- Flask
- Flask-SQLAlchemy
- Flask-Login
- Flask-Limiter
- SQLite / PostgreSQL
- OpenAI / Gemini / GLM 兼容 AI 分析服务
- Neo4j 图数据库服务

## 目录结构

```text
.
├─ app.py / wsgi.py / start.py / run_backend_clean.py  # Flask 入口
├─ *_service.py / food_*.py / mixed_food_*.py           # 后端业务与 AI 能力
├─ backend/                     # 蓝图路由与配置
├─ frontend/
│  ├─ src/
│  │  ├─ mobile/                # APP 页面与移动端状态
│  │  ├─ router/                # APP Hash 路由
│  │  ├─ components/            # APP 与共享业务组件
│  │  ├─ composables/           # MediaPipe 等组合式逻辑
│  │  ├─ views/                 # 健康、社区、商业等 APP 页面
│  │  ├─ assets/                # 前端源码资源
│  │  └─ utils/                 # 训练会话、动作引擎与原生桥接
│  ├─ examples/                 # 数字人与餐量模型入口
│  ├─ public/                   # APP 打包资源
│  ├─ android/                  # Capacitor Android 工程
│  └─ node_modules/             # 本地依赖（忽略）
├─ data/
│  ├─ assistant/                # 智能小凯助手知识库
│  ├─ assistant_fitness_knowledge.json
│  └─ foodwake-main/            # 本地食物数据库
├─ datasets/                    # SVM 训练/验证特征与公开原始数据
├─ models/                      # SVM 模型与评测指标
├─ scripts/                     # 训练、构建、启动与停止脚本
├─ tests/                       # 后端、前端契约与动作准确性测试
├─ deploy/                      # 阿里云部署配置与说明
├─ release/android/             # 调试 APK 与构建收据
├─ instance/                    # 本地 SQLite 数据库（忽略）
├─ runtime_data/                # 本地运行数据（忽略）
├─ docs/
│  ├─ architecture/             # 架构与迁移设计
│  ├─ development/              # 开发计划、规格与验证记录
│  ├─ evaluation/               # 模型、食物识别评估报告
│  ├─ guides/                   # 数据集与模型训练指引
│  └─ project/                  # 项目总览、需求与生产清单
├─ requirements.txt
├─ .env.example
└─ README.md
```

## 本地启动

### 1. 安装后端依赖并初始化数据库

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# 首次运行前从 .env.example 复制并配置 .env，确认 DATABASE_URL 指向目标库。
.venv\Scripts\python.exe init_db.py init --env-file .env
.venv\Scripts\python.exe start.py
```

默认后端地址：

```text
http://127.0.0.1:5001
```

### 2. 启动 APP 调试服务

```bash
cd frontend
npm install
npm run dev
```

调试配置位于 `frontend/.env.mobile-debug`，仅允许连接本机 HTTP 后端。

### 3. 构建并同步 Android

```bash
cd frontend
npm run build:mobile
npm run android:sync
```

生产 API 地址配置位于 `frontend/.env.mobile`。构建产物输出到 `frontend/dist-mobile`，随后由 Capacitor 复制到 `frontend/android/app/src/main/assets/public`。

构建调试版 APK 可使用：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_webapp_debug.ps1 -Offline
```

生成文件位于 `release/android/FitMind-WebApp-0.3.0-debug.apk`，并同步更新同目录的 `build-receipt.json`。

## 环境变量

复制 `.env.example` 为 `.env`，按需填写：

```env
SECRET_KEY=your-secret-key
DATABASE_URL=sqlite-or-postgresql-url
OPENAI_API_KEY=your-openai-api-key
DOUBAO_API_KEY=your-doubao-api-key
DOUBAO_ENDPOINT_ID=your-doubao-endpoint-id
GLM_API_KEY=your-glm-api-key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password
```

数据库维护请在服务器或开发机上运行命令行工具。旧库补列、备份与复核步骤见[数据库维护说明](deploy/aliyun/deployment-guide.md#数据库维护)。

## 测试

```powershell
.venv\Scripts\python.exe -X utf8 tests\test_frontend_regressions.py
.venv\Scripts\python.exe -X utf8 -m pytest tests -q --ignore=tests/test_ai_core.py
```

前端 Node 测试（在 `frontend` 目录执行）：

```powershell
node --test
```

完整本地回归建议使用隔离数据库，避免测试账号污染开发数据库：

```powershell
$env:DATABASE_URL = 'sqlite:///:memory:'
.venv\Scripts\python.exe -X utf8 -m pytest tests -q --ignore=tests/test_ai_core.py
```

## 文档入口

- 文档索引：[docs/README.md](docs/README.md)
- 当前 AI 交接（2026-12-19）：[docs/development/yuanshen-v2/HANDOFF-AI-2026-12-19.md](docs/development/yuanshen-v2/HANDOFF-AI-2026-12-19.md)
- 当前任务状态：[docs/development/yuanshen-v2/STATUS-2026-12-19.md](docs/development/yuanshen-v2/STATUS-2026-12-19.md)；[测试文档总索引](docs/testing/README.md)
- 当前结构与能力：[docs/architecture/current-state.md](docs/architecture/current-state.md)
- 模型与食物识别评估：[docs/evaluation/](docs/evaluation/)
- 早期 APP 交接记录：[docs/development/plans/2026-11-14-app-handoff.md](docs/development/plans/2026-11-14-app-handoff.md)
