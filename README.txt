========================================
  料源地识别系统 — 部署与使用说明
========================================

支持平台：Windows / CentOS (Linux)

========================================
  Linux (CentOS) 部署
========================================

1. 将项目文件复制到 /opt/quarry_vision/

2. 进入目录，添加执行权限并部署：
   cd /opt/quarry_vision/
   chmod +x *.sh
   bash deploy.sh

3. 部署完成后自动启动，访问：
   http://<服务器IP>:8000

4. 放样本：
   /opt/quarry_vision/dataset_multi/1标/source_positive/
   /opt/quarry_vision/dataset_multi/1标/_NEGATIVE/
   ...
   /opt/quarry_vision/dataset_multi/6标/source_positive/
   /opt/quarry_vision/dataset_multi/6标/_NEGATIVE/

5. 页面里选择料源地，点"构建当前料源索引"后再识别。

   Linux 常用命令：
   查看状态: sudo systemctl status quarry_vision
   重启服务: sudo systemctl restart quarry_vision
   查看日志: sudo journalctl -u quarry_vision -f

========================================
  Windows 部署
========================================

1. 双击 start_local.bat
2. 打开浏览器访问 http://127.0.0.1:8000
3. 样本放置同上（dataset_multi 目录下）
4. 页面里选择料源地，点"构建当前料源索引"后再识别
5. 需要公网访问时，双击 start_cloudflare_tunnel.bat

========================================
  说明
========================================

- 当前模式是手动正负样本模式
- 每个料源地只读取自己的 source_positive 和 _NEGATIVE
- 不会自动把其他 5 个料源地当负样本

判定后的图片和结果保存在 backend_archive 目录：
  日期/料源地/时间编号/
  ├── 拍摄原图.jpg
  ├── 识别处理图.jpg
  └── 识别结果.json
