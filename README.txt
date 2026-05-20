使用方法：
1. 双击 start_local.bat
2. 打开浏览器访问 http://127.0.0.1:8000
3. 程序首次启动后，会自动创建 dataset_multi、indexes 等文件夹
4. 按下面方式放样本：
   dataset_multi\1标\source_positive\
   dataset_multi\1标\_NEGATIVE\
   ...
   dataset_multi\6标\source_positive\
   dataset_multi\6标\_NEGATIVE\
5. 页面里选择料源地，点“构建当前料源索引”后再识别
6. 需要公网访问时，再双击 start_cloudflare_tunnel.bat

说明：
- 当前模式是手动正负样本模式
- 每个料源地只读取自己的 source_positive 和 _NEGATIVE
- 不会自动把其他 5 个料源地当负样本
判定后的图片和结果保存在这里：

D:\料源地识别\backend_archive

保存规则是：

D:\料源地识别\backend_archive\日期\料源地\时间编号\