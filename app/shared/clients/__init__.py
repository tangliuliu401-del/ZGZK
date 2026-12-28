"""
共享客户端统一出口。
"""
from app.shared.clients.milvus_utils import (
    create_hybrid_search_requests,
    get_milvus_client,
    hybrid_search,
)
from app.shared.clients.minio_utils import get_minio_client

_HISTORY_EXPORTS = (
    "clear_history",
    "get_history_mongo_tool",
    "get_recent_messages",
    "save_chat_message",
    "update_message_item_names",
)

__all__ = [
    "create_hybrid_search_requests",
    "get_milvus_client",
    "hybrid_search",
    "get_minio_client",
    *_HISTORY_EXPORTS,
]


def __getattr__(name: str):
    # 历史记录模块导入时会连接 MongoDB，仅在使用历史记录功能时加载。
    if name in _HISTORY_EXPORTS:
        from . import mongo_history_utils

        return getattr(mongo_history_utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
