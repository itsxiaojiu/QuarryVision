#!/bin/bash
set -e

APP_DIR="/opt/quarry_vision"

echo "===== 料源地识别系统 部署脚本 ====="

# 如果当前不在目标目录，复制项目文件
if [ "$(pwd)" != "$APP_DIR" ]; then
    echo "复制项目文件到 $APP_DIR ..."
    sudo mkdir -p "$APP_DIR"
    sudo cp -r ./* "$APP_DIR/"
    sudo cp -r .gitignore "$APP_DIR/" 2>/dev/null || true
    sudo chown -R "$USER:$USER" "$APP_DIR"
    cd "$APP_DIR"
fi

echo "当前部署目录: $(pwd)"

# 创建虚拟环境
if [ ! -d "venv" ]; then
    echo "创建 Python 虚拟环境..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "安装依赖..."
pip install -r requirements.txt

# 注册 systemd 服务
SERVICE_FILE="/etc/systemd/system/quarry_vision.service"
echo "注册 systemd 服务..."
sudo cp quarry_vision.service "$SERVICE_FILE"
sudo systemctl daemon-reload
sudo systemctl enable quarry_vision
sudo systemctl restart quarry_vision

echo ""
echo "===== 部署完成 ====="
echo "服务状态:"
sudo systemctl --no-pager status quarry_vision | head -10
echo ""
echo "访问地址: http://$(hostname -I | awk '{print $1}'):8000"
echo ""
echo "常用命令:"
echo "  查看状态: sudo systemctl status quarry_vision"
echo "  重启服务: sudo systemctl restart quarry_vision"
echo "  查看日志: sudo journalctl -u quarry_vision -f"
