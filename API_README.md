# Wan2.2 FastAPI Server

这是一个为 Wan2.2 视频生成模型创建的 FastAPI 接口服务器，提供 HTTP API 来远程调用视频生成功能。

## 🚀 快速开始

### 1. 安装依赖
```bash
# 安装基础依赖
pip install -r requirements.txt

# 安装 API 服务器依赖
pip install -r requirements_api.txt
```

### 2. 启动服务器
```bash
# 使用默认配置启动 (端口 8000)
./start_api_server.sh

# 自定义配置
./start_api_server.sh --port 8080 --output-dir /data/wan2_outputs
```

### 3. 使用方式

#### 网页界面
- 打开 `web_interface.html` 或访问 `http://localhost:8000/docs`

#### Python 客户端
```python
from client_example import Wan2APIClient

client = Wan2APIClient("http://localhost:8000")
client.generate_and_download(
    prompt="一只可爱的小猫在海边弹吉他",
    save_path="./output.mp4",
    task="ti2v-5B",
    ckpt_dir="/path/to/Wan2.2-TI2V-5B"
)
```

#### curl 命令
```bash
# 文本转视频
curl -X POST "http://localhost:8000/generate/text-to-video" \
  -H "Content-Type: application/json" \
  -d '{"task": "ti2v-5B", "prompt": "一只猫弹吉他", "ckpt_dir": "/path/to/model"}'
```

## 📁 新增文件

- `api_server.py` - FastAPI 服务器主文件
- `client_example.py` - Python 客户端示例
- `requirements_api.txt` - API 服务器依赖
- `start_api_server.sh` - 启动脚本
- `web_interface.html` - 网页界面

## 🎯 特性

✅ 异步任务处理  
✅ 支持所有三种 Wan2.2 模型  
✅ 文件上传支持  
✅ 自动资源管理  
✅ Web 界面和 REST API  
✅ 完整文档和示例  

## 📄 API 接口

- `POST /generate/text-to-video` - 文本转视频
- `POST /generate/image-to-video` - 图像转视频  
- `GET /task/{task_id}/status` - 查询任务状态
- `GET /download/{task_id}` - 下载视频
- `GET /models/info` - 获取模型信息

更多详细信息请查看 Swagger 文档：`http://localhost:8000/docs`
