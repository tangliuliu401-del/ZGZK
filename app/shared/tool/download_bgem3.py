"""将 BGE-M3 下载到当前项目的 ai_models/BAAI/bge-m3。"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_CACHE = PROJECT_ROOT / "ai_models"


def main():
    # ModelScope 在导入时读取会话目录，和存放模型的 cache_dir 相互独立。
    credentials = MODEL_CACHE / ".modelscope" / "credentials"
    os.environ.setdefault("MODELSCOPE_CREDENTIALS_PATH", str(credentials))

    from modelscope.hub.snapshot_download import snapshot_download

    model_dir = snapshot_download("BAAI/bge-m3", cache_dir=str(MODEL_CACHE))
    print(f"模型已下载到: {model_dir}")


if __name__ == "__main__":
    main()
