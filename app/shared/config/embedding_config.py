"""
Embedding 配置模块，负责读取向量模型相关环境变量。
"""
from dataclasses import dataclass
from pathlib import Path

from app.shared.config.common import env_bool, env_str


@dataclass
class EmbeddingConfig:
    bge_m3_path: str
    bge_m3: str
    bge_device: str
    bge_fp16: bool


def _resolve_bge_m3_path() -> str:
    """以项目根目录为基准解析本地模型路径，留空时使用模型名称。"""
    value = env_str("BGE_M3_PATH").strip()
    if not value:
        return ""
    project_root = Path(__file__).resolve().parents[3]
    return str((project_root / Path(value).expanduser()).resolve())


embedding_config = EmbeddingConfig(
    bge_m3_path=_resolve_bge_m3_path(),
    bge_m3=env_str("BGE_M3"),
    bge_device=env_str("BGE_DEVICE"),
    bge_fp16=env_bool("BGE_FP16"),
)
