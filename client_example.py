#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wan2.2 API客户端示例
演示如何使用FastAPI接口来生成视频
"""

import json
import time
import requests
from pathlib import Path
from typing import Optional

class Wan2APIClient:
    """Wan2.2 API客户端"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        初始化客户端
        
        Args:
            base_url: API服务器地址
        """
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
    
    def health_check(self) -> dict:
        """健康检查"""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def get_models_info(self) -> dict:
        """获取模型信息"""
        response = self.session.get(f"{self.base_url}/models/info")
        response.raise_for_status()
        return response.json()
    
    def generate_text_to_video(
        self,
        prompt: str,
        task: str = "ti2v-5B",
        ckpt_dir: str = "/path/to/model",
        size: str = "1280*704",
        **kwargs
    ) -> str:
        """
        文本转视频生成
        
        Args:
            prompt: 文本提示
            task: 任务类型 (t2v-A14B, ti2v-5B)
            ckpt_dir: 模型检查点目录
            size: 视频尺寸
            **kwargs: 其他参数
            
        Returns:
            task_id: 任务ID
        """
        data = {
            "task": task,
            "prompt": prompt,
            "ckpt_dir": ckpt_dir,
            "size": size,
            **kwargs
        }
        
        response = self.session.post(
            f"{self.base_url}/generate/text-to-video",
            json=data
        )
        response.raise_for_status()
        return response.json()["task_id"]
    
    def generate_image_to_video(
        self,
        prompt: str,
        image_path: str,
        task: str = "ti2v-5B",
        ckpt_dir: str = "/path/to/model",
        size: str = "1280*704",
        **kwargs
    ) -> str:
        """
        图像转视频生成
        
        Args:
            prompt: 文本提示
            image_path: 输入图像路径
            task: 任务类型 (i2v-A14B, ti2v-5B)
            ckpt_dir: 模型检查点目录
            size: 视频尺寸
            **kwargs: 其他参数
            
        Returns:
            task_id: 任务ID
        """
        # 准备表单数据
        data = {
            "task": task,
            "prompt": prompt,
            "ckpt_dir": ckpt_dir,
            "size": size,
        }
        
        # 添加其他参数
        for key, value in kwargs.items():
            data[key] = value
        
        # 上传文件
        with open(image_path, 'rb') as f:
            files = {"image": (Path(image_path).name, f, "image/jpeg")}
            response = self.session.post(
                f"{self.base_url}/generate/image-to-video",
                data=data,
                files=files
            )
        
        response.raise_for_status()
        return response.json()["task_id"]
    
    def get_task_status(self, task_id: str) -> dict:
        """获取任务状态"""
        response = self.session.get(f"{self.base_url}/task/{task_id}/status")
        response.raise_for_status()
        return response.json()
    
    def download_video(self, task_id: str, save_path: str) -> None:
        """下载生成的视频"""
        response = self.session.get(f"{self.base_url}/download/{task_id}")
        response.raise_for_status()
        
        with open(save_path, 'wb') as f:
            f.write(response.content)
    
    def wait_for_completion(self, task_id: str, check_interval: int = 30, timeout: int = 3600) -> dict:
        """等待任务完成"""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            status = self.get_task_status(task_id)
            
            if status["status"] == "completed":
                return status
            elif status["status"] == "failed":
                raise Exception(f"任务失败: {status.get('message', '未知错误')}")
            
            print(f"任务状态: {status['status']}, 等待 {check_interval} 秒...")
            time.sleep(check_interval)
        
        raise TimeoutError(f"任务超时 (> {timeout} 秒)")
    
    def generate_and_download(
        self,
        prompt: str,
        save_path: str,
        image_path: Optional[str] = None,
        task: str = "ti2v-5B",
        ckpt_dir: str = "/path/to/model",
        **kwargs
    ) -> dict:
        """
        生成视频并下载（一站式服务）
        
        Args:
            prompt: 文本提示
            save_path: 保存路径
            image_path: 输入图像路径（可选）
            task: 任务类型
            ckpt_dir: 模型检查点目录
            **kwargs: 其他参数
            
        Returns:
            任务状态信息
        """
        print(f"开始生成视频...")
        print(f"提示: {prompt}")
        
        # 提交任务
        if image_path:
            task_id = self.generate_image_to_video(
                prompt=prompt,
                image_path=image_path,
                task=task,
                ckpt_dir=ckpt_dir,
                **kwargs
            )
            print(f"图像转视频任务已提交，任务ID: {task_id}")
        else:
            task_id = self.generate_text_to_video(
                prompt=prompt,
                task=task,
                ckpt_dir=ckpt_dir,
                **kwargs
            )
            print(f"文本转视频任务已提交，任务ID: {task_id}")
        
        # 等待完成
        status = self.wait_for_completion(task_id)
        print(f"视频生成完成！耗时: {status.get('generation_time', 0):.2f} 秒")
        
        # 下载视频
        self.download_video(task_id, save_path)
        print(f"视频已保存到: {save_path}")
        
        return status


def main():
    """主函数 - 使用示例"""
    # 创建客户端
    client = Wan2APIClient("http://localhost:8000")
    
    try:
        # 健康检查
        health = client.health_check()
        print("服务器状态:", health)
        
        # 获取模型信息
        models = client.get_models_info()
        print("支持的模型:", json.dumps(models, indent=2, ensure_ascii=False))
        
        # 示例1: 文本转视频
        print("\n=== 示例1: 文本转视频 ===")
        prompt1 = "一只可爱的小猫在海边弹吉他，夕阳西下，海浪轻拍沙滩"
        
        status1 = client.generate_and_download(
            prompt=prompt1,
            save_path="./output_t2v.mp4",
            task="ti2v-5B",
            ckpt_dir="/home/liyong/video/models/Wan2.2-TI2V-5B",
            size="1280*704",
            frame_num=121,
            base_seed=42
        )
        
        print(f"文本转视频完成: {status1}")
        
        # 示例2: 图像转视频 (如果有图像文件)
        image_path = "./examples/i2v_input.JPG"
        if Path(image_path).exists():
            print("\n=== 示例2: 图像转视频 ===")
            prompt2 = "图片中的猫咪开始慢慢眨眼，微风吹动它的毛发"
            
            status2 = client.generate_and_download(
                prompt=prompt2,
                save_path="./output_i2v.mp4",
                image_path=image_path,
                task="ti2v-5B",
                ckpt_dir="/home/liyong/video/models/Wan2.2-TI2V-5B",
                size="1280*704",
                frame_num=121,
                base_seed=42
            )
            
            print(f"图像转视频完成: {status2}")
        
    except Exception as e:
        print(f"错误: {e}")


if __name__ == "__main__":
    main()
