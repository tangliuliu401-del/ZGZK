"""将带有稠密、稀疏向量的文档切片写入 Milvus。"""
import json
from typing import Any

from pymilvus import DataType

from app.infra.vectorstore import milvus_gateway
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import MILVUS_DEFAULT_VARCHAR_MAX_LENGTH, MILVUS_VECTOR_DIM
from app.shared.runtime.logger import logger, step_log

MILVUS_CHUNK_CONTENT_MAX_LENGTH = 65535


@step_log("require_chunks")
def require_chunks(state: ImportGraphState) -> list[dict[str, Any]]:
    """优先取向量化节点的输出，兼容只传 chunks 的调用方式。"""
    chunks = state.get("embeddings_content") or state.get("chunks", [])
    if not chunks:
        raise ValueError("切片为空，无法写入 Milvus")

    # 先检查整批数据，避免因切片缺少向量或字段超长而误删旧数据。
    for i, chunk in enumerate(chunks, start=1):
        if len(chunk.get("dense_vector", [])) != MILVUS_VECTOR_DIM or not chunk.get("sparse_vector"):
            raise ValueError(f"第 {i} 个切片的稠密向量维度错误或缺少稀疏向量")
        chunk.setdefault("file_title", state.get("file_title", ""))
        chunk.setdefault("item_name", state.get("item_name", ""))
        chunk.setdefault("parent_title", chunk.get("title", ""))
        chunk.setdefault("part", 1)
        if state.get("item_name") and chunk["item_name"] != state["item_name"]:
            raise ValueError(f"第 {i} 个切片的 item_name 与当前主体不一致")
        for field in ("file_title", "item_name", "title", "parent_title", "content"):
            value = chunk.get(field)
            limit = MILVUS_CHUNK_CONTENT_MAX_LENGTH if field == "content" else MILVUS_DEFAULT_VARCHAR_MAX_LENGTH
            if not isinstance(value, str) or len(value.encode("utf-8")) > limit:
                raise ValueError(f"第 {i} 个切片的 {field} 缺失、类型错误或超过 {limit} 字节")
        if not isinstance(chunk["part"], int) or not -128 <= chunk["part"] <= 127:
            raise ValueError(f"第 {i} 个切片的 part 超出 INT8 范围")
    return chunks


# 保留原文件里的校验入口。
validate_and_get_chunks = require_chunks


@step_log("prepare_chunks_collection")
def prepare_chunks_collection() -> None:
    """首次入库时创建切片集合及两种向量索引。"""
    milvus_client = milvus_gateway.client
    if milvus_client is None:
        raise ConnectionError("无法连接 Milvus，请检查服务是否启动及 MILVUS_URL 配置")
    collection_name = milvus_gateway.chunks_collection
    if milvus_client.has_collection(collection_name=collection_name):
        return

    schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)
    schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=MILVUS_DEFAULT_VARCHAR_MAX_LENGTH)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=MILVUS_DEFAULT_VARCHAR_MAX_LENGTH)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=MILVUS_DEFAULT_VARCHAR_MAX_LENGTH)
    schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=MILVUS_DEFAULT_VARCHAR_MAX_LENGTH)
    schema.add_field(field_name="part", datatype=DataType.INT8)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=MILVUS_CHUNK_CONTENT_MAX_LENGTH)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=MILVUS_VECTOR_DIM)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_type="AUTOINDEX",
        index_name="dense_vector_index",
        metric_type="IP",
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        index_name="sparse_vector_index",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )
    milvus_client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)


@step_log("remove_old_chunks")
def remove_old_chunks(item_name: str) -> None:
    """按主体名精确删除旧切片，转义名称中的引号和反斜杠。"""
    milvus_gateway.client.delete(
        collection_name=milvus_gateway.chunks_collection,
        filter=f"item_name == {json.dumps(item_name, ensure_ascii=False)}",
    )


@step_log("insert_chunks")
def insert_chunks(chunks: list[dict]) -> None:
    """批量插入切片，将 Milvus 自动生成的主键回写到对应切片。"""
    # 重复运行同一份 state 时，不能把上次的自增主键再次提交。
    data = [{k: v for k, v in chunk.items() if k != "chunk_id"} for chunk in chunks]
    result = milvus_gateway.client.insert(
        collection_name=milvus_gateway.chunks_collection,
        data=data,
    )
    ids = result.get("ids", [])
    if len(ids) != len(chunks):
        raise RuntimeError("Milvus 返回的主键数量与切片数量不一致")
    for chunk, chunk_id in zip(chunks, ids):
        chunk["chunk_id"] = chunk_id
    logger.info(f"插入数据成功! 总条数:{result.get('insert_count', 0)}")
    logger.info(f"插入数据主键回显:{ids}")


@step_log("index_chunks")
def index_chunks(state: ImportGraphState) -> ImportGraphState:
    """校验切片、准备集合、删除同一主体的旧切片并写入新切片。"""
    chunks = require_chunks(state)
    prepare_chunks_collection()
    item_name = state.get("item_name", "")
    if item_name:
        remove_old_chunks(item_name)
    insert_chunks(chunks)
    return state
