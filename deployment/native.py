"""原生部署仅使用严格v3检查点；无统一模型或历史兼容复制器。"""
from deployment.contracts import sha256_file
from inference.native import load_model_checkpoint, read_inference_checkpoint

__all__ = ['sha256_file','load_model_checkpoint','read_inference_checkpoint']
