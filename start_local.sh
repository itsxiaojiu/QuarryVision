#!/bin/bash
set -e

cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "检查依赖..."
pip install -r requirements.txt -q

echo "启动料源地识别系统..."
exec python -m uvicorn app:app --host 0.0.0.0 --port 8000
