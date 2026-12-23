#!/usr/bin/env python3

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "instance" / "fitness_app.db"


def install_requirements():
    """Install dependencies with the active Python interpreter."""
    print("正在安装依赖包...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=ROOT)


def create_database():
    """Create the local development database if needed."""
    print("正在创建数据库...")
    from app import app, db

    with app.app_context():
        db.create_all()
        print("数据库创建成功！")


def start_app():
    """Start the local Flask app."""
    print("启动健身饮食管理应用...")
    print("=" * 50)
    print("应用已启动！")
    print("访问地址: http://127.0.0.1:5001")
    print("按 Ctrl+C 停止应用")
    print("=" * 50)

    from app import app

    app.run(debug=True, host="0.0.0.0", port=5001, use_reloader=False)


if __name__ == "__main__":
    try:
        should_install = "--install" in sys.argv or not DB_PATH.exists()
        if should_install:
            install_requirements()
        create_database()
        start_app()
    except KeyboardInterrupt:
        print("\n应用已停止")
    except Exception as exc:
        print(f"启动失败: {exc}")
        print("请尝试运行: python start.py --install")
