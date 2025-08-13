#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI Server for Wan2.2 Video Generation
提供HTTP API接口来生成视频
"""

import asyncio
import logging
import os
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
import shutil
import base64
from io import BytesIO

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image
import torch

# 添加wan模块路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.utils.utils import save_video

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(stream=sys.stdout)]
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Wan2.2 Video Generation API",
    description="API服务用于Wan2.2视频生成模型",
    version="1.0.0"
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局配置
class ServerConfig:
    def __init__(self):
        self.output_dir = "/tmp/wan2_api_outputs"
        self.max_file_size = 50 * 1024 * 1024  # 50MB
        self.cleanup_interval = 3600  # 1小时清理一次临时文件
        self.file_retention_time = 24 * 3600  # 文件保留24小时
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

config = ServerConfig()

# 请求模型
class VideoGenerationRequest(BaseModel):
    task: str = Field(..., description="任务类型", enum=["t2v-A14B", "i2v-A14B", "ti2v-5B"])
    prompt: str = Field(..., description="生成视频的文本提示")
    size: str = Field(default="1280*720", description="视频尺寸")
    frame_num: Optional[int] = Field(default=None, description="视频帧数 (4n+1)")
    ckpt_dir: str = Field(..., description="模型检查点目录路径")
    sample_steps: Optional[int] = Field(default=None, description="采样步数")
    sample_shift: Optional[float] = Field(default=None, description="采样偏移")
    sample_guide_scale: Optional[float] = Field(default=None, description="分类器自由引导比例")
    base_seed: int = Field(default=-1, description="随机种子")
    sample_solver: str = Field(default="unipc", description="采样器", enum=["unipc", "dpm++"])
    offload_model: bool = Field(default=True, description="是否将模型卸载到CPU以节省显存")
    convert_model_dtype: bool = Field(default=True, description="是否转换模型数据类型")
    t5_cpu: bool = Field(default=True, description="是否将T5模型放在CPU上")

class GenerationResponse(BaseModel):
    task_id: str = Field(..., description="任务ID")
    status: str = Field(..., description="任务状态")
    message: str = Field(..., description="状态消息")
    download_url: Optional[str] = Field(None, description="视频下载链接")
    generation_time: Optional[float] = Field(None, description="生成耗时(秒)")

# 任务状态管理
class TaskManager:
    def __init__(self):
        self.tasks: Dict[str, Dict[str, Any]] = {}
    
    def create_task(self, task_id: str, request_data: dict) -> None:
        """创建新任务"""
        self.tasks[task_id] = {
            "status": "pending",
            "request_data": request_data,
            "created_at": datetime.now(),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "output_file": None,
            "generation_time": None
        }
    
    def update_task_status(self, task_id: str, status: str, **kwargs) -> None:
        """更新任务状态"""
        if task_id in self.tasks:
            self.tasks[task_id]["status"] = status
            for key, value in kwargs.items():
                self.tasks[task_id][key] = value
    
    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务信息"""
        return self.tasks.get(task_id)
    
    def cleanup_old_tasks(self) -> None:
        """清理旧任务"""
        current_time = datetime.now()
        to_remove = []
        
        for task_id, task_info in self.tasks.items():
            if (current_time - task_info["created_at"]).total_seconds() > config.file_retention_time:
                # 删除输出文件
                if task_info.get("output_file") and os.path.exists(task_info["output_file"]):
                    try:
                        os.remove(task_info["output_file"])
                        logger.info(f"Cleaned up file: {task_info['output_file']}")
                    except Exception as e:
                        logger.error(f"Error cleaning up file {task_info['output_file']}: {e}")
                to_remove.append(task_id)
        
        for task_id in to_remove:
            del self.tasks[task_id]
            logger.info(f"Cleaned up task: {task_id}")

task_manager = TaskManager()

def validate_request(request: VideoGenerationRequest) -> None:
    """验证请求参数"""
    # 检查任务类型
    if request.task not in WAN_CONFIGS:
        raise HTTPException(status_code=400, detail=f"不支持的任务类型: {request.task}")
    
    # 检查模型目录
    if not os.path.exists(request.ckpt_dir):
        raise HTTPException(status_code=400, detail=f"模型目录不存在: {request.ckpt_dir}")
    
    # 检查尺寸
    if request.size not in SUPPORTED_SIZES.get(request.task, []):
        raise HTTPException(
            status_code=400, 
            detail=f"任务 {request.task} 不支持尺寸 {request.size}, 支持的尺寸: {', '.join(SUPPORTED_SIZES.get(request.task, []))}"
        )
    
    # 验证帧数
    if request.frame_num is not None and (request.frame_num - 1) % 4 != 0:
        raise HTTPException(status_code=400, detail="frame_num 必须是 4n+1 的格式")

async def generate_video_async(task_id: str, request: VideoGenerationRequest, image_path: Optional[str] = None) -> None:
    """异步生成视频"""
    try:
        task_manager.update_task_status(task_id, "running", started_at=datetime.now())
        
        # 设置配置
        cfg = WAN_CONFIGS[request.task]
        
        # 设置默认值
        sample_steps = request.sample_steps or cfg.sample_steps
        sample_shift = request.sample_shift or cfg.sample_shift
        sample_guide_scale = request.sample_guide_scale or cfg.sample_guide_scale
        frame_num = request.frame_num or cfg.frame_num
        
        # 生成随机种子
        if request.base_seed < 0:
            import random
            base_seed = random.randint(0, sys.maxsize)
        else:
            base_seed = request.base_seed
        
        # 加载图像（如果有）
        img = None
        if image_path and os.path.exists(image_path):
            img = Image.open(image_path).convert("RGB")
        
        logger.info(f"Task {task_id}: Starting video generation with {request.task}")
        
        # 生成视频
        start_time = datetime.now()
        
        if "t2v" in request.task:
            logger.info(f"Task {task_id}: Creating WanT2V pipeline")
            wan_t2v = wan.WanT2V(
                config=cfg,
                checkpoint_dir=request.ckpt_dir,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=request.t5_cpu,
                convert_model_dtype=request.convert_model_dtype,
            )
            
            video = wan_t2v.generate(
                request.prompt,
                size=SIZE_CONFIGS[request.size],
                frame_num=frame_num,
                shift=sample_shift,
                sample_solver=request.sample_solver,
                sampling_steps=sample_steps,
                guide_scale=sample_guide_scale,
                seed=base_seed,
                offload_model=request.offload_model
            )
            
        elif "ti2v" in request.task:
            logger.info(f"Task {task_id}: Creating WanTI2V pipeline")
            wan_ti2v = wan.WanTI2V(
                config=cfg,
                checkpoint_dir=request.ckpt_dir,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=request.t5_cpu,
                convert_model_dtype=request.convert_model_dtype,
            )
            
            video = wan_ti2v.generate(
                request.prompt,
                img=img,
                size=SIZE_CONFIGS[request.size],
                max_area=MAX_AREA_CONFIGS[request.size],
                frame_num=frame_num,
                shift=sample_shift,
                sample_solver=request.sample_solver,
                sampling_steps=sample_steps,
                guide_scale=sample_guide_scale,
                seed=base_seed,
                offload_model=request.offload_model
            )
            
        else:  # i2v
            if img is None:
                raise ValueError("I2V任务需要输入图像")
                
            logger.info(f"Task {task_id}: Creating WanI2V pipeline")
            wan_i2v = wan.WanI2V(
                config=cfg,
                checkpoint_dir=request.ckpt_dir,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=request.t5_cpu,
                convert_model_dtype=request.convert_model_dtype,
            )
            
            video = wan_i2v.generate(
                request.prompt,
                img,
                max_area=MAX_AREA_CONFIGS[request.size],
                frame_num=frame_num,
                shift=sample_shift,
                sample_solver=request.sample_solver,
                sampling_steps=sample_steps,
                guide_scale=sample_guide_scale,
                seed=base_seed,
                offload_model=request.offload_model
            )
        
        # 保存视频
        output_filename = f"{task_id}_{request.task}_{request.size.replace('*', 'x')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        output_path = os.path.join(config.output_dir, output_filename)
        
        save_video(
            tensor=video[None],
            save_file=output_path,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1)
        )
        
        generation_time = (datetime.now() - start_time).total_seconds()
        
        # 清理显存
        del video
        torch.cuda.empty_cache()
        
        # 更新任务状态
        task_manager.update_task_status(
            task_id, 
            "completed", 
            completed_at=datetime.now(),
            output_file=output_path,
            generation_time=generation_time
        )
        
        logger.info(f"Task {task_id}: Video generation completed in {generation_time:.2f}s")
        
    except Exception as e:
        logger.error(f"Task {task_id}: Error during video generation: {str(e)}")
        task_manager.update_task_status(
            task_id, 
            "failed", 
            error=str(e),
            completed_at=datetime.now()
        )

@app.get("/")
async def root():
    """API根路径 - 返回Web界面"""
    return HTMLResponse(open("web_interface.html", "r", encoding="utf-8").read())

@app.get("/interface")
async def web_interface():
    """Web界面"""
    return HTMLResponse(open("web_interface.html", "r", encoding="utf-8").read())

@app.get("/api")
async def api_info():
    """API信息"""
    return {
        "message": "Wan2.2 Video Generation API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "web_interface": "/"
    }

@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/models/info")
async def get_models_info():
    """获取支持的模型信息"""
    models_info = {}
    for task, config in WAN_CONFIGS.items():
        models_info[task] = {
            "supported_sizes": SUPPORTED_SIZES.get(task, []),
            "default_frame_num": config.frame_num,
            "default_sample_steps": config.sample_steps,
            "sample_fps": config.sample_fps,
        }
    return models_info

@app.post("/generate/text-to-video", response_model=GenerationResponse)
async def generate_text_to_video(
    background_tasks: BackgroundTasks,
    request: VideoGenerationRequest
):
    """文本转视频生成"""
    if not request.task.startswith("t2v") and not request.task.startswith("ti2v"):
        raise HTTPException(status_code=400, detail="此接口仅支持T2V和TI2V任务")
    
    validate_request(request)
    
    task_id = str(uuid.uuid4())
    task_manager.create_task(task_id, request.dict())
    
    # 在后台启动视频生成任务
    background_tasks.add_task(generate_video_async, task_id, request)
    
    return GenerationResponse(
        task_id=task_id,
        status="pending",
        message="视频生成任务已创建，正在队列中等待处理"
    )

@app.post("/generate/image-to-video", response_model=GenerationResponse)
async def generate_image_to_video(
    background_tasks: BackgroundTasks,
    task: str = Form(...),
    prompt: str = Form(...),
    image: UploadFile = File(...),
    size: str = Form(default="1280*720"),
    frame_num: Optional[int] = Form(default=None),
    ckpt_dir: str = Form(...),
    sample_steps: Optional[int] = Form(default=None),
    sample_shift: Optional[float] = Form(default=None),
    sample_guide_scale: Optional[float] = Form(default=None),
    base_seed: int = Form(default=-1),
    sample_solver: str = Form(default="unipc"),
    offload_model: bool = Form(default=True),
    convert_model_dtype: bool = Form(default=True),
    t5_cpu: bool = Form(default=True)
):
    """图像转视频生成"""
    if not task.startswith("i2v") and not task.startswith("ti2v"):
        raise HTTPException(status_code=400, detail="此接口仅支持I2V和TI2V任务")
    
    # 检查文件大小
    if image.size > config.max_file_size:
        raise HTTPException(status_code=400, detail=f"图像文件过大，最大支持 {config.max_file_size / 1024 / 1024:.1f}MB")
    
    # 检查文件类型
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="只支持图像文件")
    
    # 创建请求对象
    request = VideoGenerationRequest(
        task=task,
        prompt=prompt,
        size=size,
        frame_num=frame_num,
        ckpt_dir=ckpt_dir,
        sample_steps=sample_steps,
        sample_shift=sample_shift,
        sample_guide_scale=sample_guide_scale,
        base_seed=base_seed,
        sample_solver=sample_solver,
        offload_model=offload_model,
        convert_model_dtype=convert_model_dtype,
        t5_cpu=t5_cpu
    )
    
    validate_request(request)
    
    # 保存上传的图像
    task_id = str(uuid.uuid4())
    image_filename = f"{task_id}_input{os.path.splitext(image.filename)[1]}"
    image_path = os.path.join(config.output_dir, image_filename)
    
    try:
        with open(image_path, "wb") as buffer:
            content = await image.read()
            buffer.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存图像文件失败: {str(e)}")
    
    task_manager.create_task(task_id, request.dict())
    
    # 在后台启动视频生成任务
    background_tasks.add_task(generate_video_async, task_id, request, image_path)
    
    return GenerationResponse(
        task_id=task_id,
        status="pending",
        message="图像转视频任务已创建，正在队列中等待处理"
    )

@app.get("/task/{task_id}/status", response_model=GenerationResponse)
async def get_task_status(task_id: str):
    """获取任务状态"""
    task_info = task_manager.get_task(task_id)
    if not task_info:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    download_url = None
    if task_info["status"] == "completed" and task_info.get("output_file"):
        download_url = f"/download/{task_id}"
    
    return GenerationResponse(
        task_id=task_id,
        status=task_info["status"],
        message=task_info.get("error", ""),
        download_url=download_url,
        generation_time=task_info.get("generation_time")
    )

@app.get("/download/{task_id}")
async def download_video(task_id: str):
    """下载生成的视频"""
    task_info = task_manager.get_task(task_id)
    if not task_info:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    if task_info["status"] != "completed":
        raise HTTPException(status_code=400, detail="视频尚未生成完成")
    
    output_file = task_info.get("output_file")
    if not output_file or not os.path.exists(output_file):
        raise HTTPException(status_code=404, detail="视频文件不存在")
    
    return FileResponse(
        output_file,
        media_type="video/mp4",
        filename=os.path.basename(output_file)
    )

@app.get("/tasks")
async def list_tasks():
    """列出所有任务"""
    tasks = []
    for task_id, task_info in task_manager.tasks.items():
        tasks.append({
            "task_id": task_id,
            "status": task_info["status"],
            "created_at": task_info["created_at"].isoformat(),
            "task_type": task_info["request_data"].get("task"),
            "generation_time": task_info.get("generation_time")
        })
    return {"tasks": tasks}

@app.delete("/task/{task_id}")
async def delete_task(task_id: str):
    """删除任务及其文件"""
    task_info = task_manager.get_task(task_id)
    if not task_info:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    # 删除输出文件
    if task_info.get("output_file") and os.path.exists(task_info["output_file"]):
        try:
            os.remove(task_info["output_file"])
        except Exception as e:
            logger.error(f"Error deleting file {task_info['output_file']}: {e}")
    
    # 删除任务记录
    del task_manager.tasks[task_id]
    
    return {"message": f"任务 {task_id} 已删除"}

@app.on_event("startup")
async def startup_event():
    """服务启动事件"""
    logger.info("Wan2.2 Video Generation API Server starting...")
    logger.info(f"Output directory: {config.output_dir}")
    
    # 启动定期清理任务
    async def cleanup_task():
        while True:
            try:
                task_manager.cleanup_old_tasks()
                await asyncio.sleep(config.cleanup_interval)
            except Exception as e:
                logger.error(f"Error in cleanup task: {e}")
                await asyncio.sleep(60)
    
    asyncio.create_task(cleanup_task())

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Wan2.2 Video Generation API Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务器主机地址")
    parser.add_argument("--port", type=int, default=8000, help="服务器端口")
    parser.add_argument("--workers", type=int, default=1, help="工作进程数")
    parser.add_argument("--output-dir", type=str, default="/tmp/wan2_api_outputs", help="输出目录")
    
    args = parser.parse_args()
    
    # 更新配置
    config.output_dir = args.output_dir
    os.makedirs(config.output_dir, exist_ok=True)
    
    logger.info(f"Starting server on {args.host}:{args.port}")
    
    uvicorn.run(
        "api_server:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=False
    )
