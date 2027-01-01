"""Item name recognition and Milvus indexing service."""
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from pymilvus import DataType

from app.infra.llm import llm_provider
from app.infra.vectorstore import milvus_gateway
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import (
    ITEM_NAME_CONTEXT_CHUNK_K,
    ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS,
    MILVUS_DEFAULT_VARCHAR_MAX_LENGTH,
    MILVUS_VECTOR_DIM,
)
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger, step_log
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string


@step_log("validate_chunks_and_title")
def validate_chunks_and_title(state: ImportGraphState) -> tuple[list[dict], str]:
    """Validate chunks (loading chunks.json fallback if needed) and file_title."""
    chunks = state.get("chunks", [])
    file_title = state.get("file_title")
    md_path = state.get("md_path")

    if not chunks and md_path and Path(md_path).is_file():
        json_file_obj = Path(md_path).parent / "chunks.json"
        if json_file_obj.is_file():
            chunks = json.loads(json_file_obj.read_text(encoding="utf-8"))
            state["chunks"] = chunks

    if not chunks:
        logger.error("chunks没有内容,无法继续业务!")
        raise ValueError("chunks没有内容,无法继续业务!")

    if not file_title:
        logger.warning("file_title为空给与默认值处理!")
        file_title = "default_title"
        state["file_title"] = file_title

    return chunks, file_title


@step_log("build_document_context")
def build_document_context(chunks: list[dict]) -> str:
    """Build bounded context string from the leading chunks."""
    current_chunks = chunks[:ITEM_NAME_CONTEXT_CHUNK_K]
    chunk_str_list: list[str] = []
    for index, item in enumerate(current_chunks, start=1):
        chunk_str_list.append(f"切片:{index},标题:{item.get('title', '')},内容:{item.get('content', '')}")
    chunk_str = "\n".join(chunk_str_list)
    return chunk_str[:ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS]


@step_log("recognize_item_name")
def recognize_item_name(context: str, file_title: str) -> str:
    """Call LLM to recognize item_name with file_title fallback."""
    llm = llm_provider.chat()
    system_prompt_str = load_prompt("product_recognition_system")
    user_prompt_str = load_prompt("item_name_recognition", file_title=file_title, context=context)
    messages = [
        SystemMessage(content=system_prompt_str),
        HumanMessage(content=user_prompt_str),
    ]
    item_name = (llm | StrOutputParser()).invoke(messages).strip()
    return item_name or file_title


@step_log("apply_item_name")
def apply_item_name(chunks: list[dict], item_name: str) -> list[dict]:
    """Attach recognized item_name to every chunk."""
    for chunk in chunks:
        chunk["item_name"] = item_name
    return chunks


@step_log("embed_item_name")
def embed_item_name(item_name: str) -> tuple[list[float], dict[int, float]]:
    """Generate dense and sparse embeddings for item_name."""
    result = llm_provider.embed_documents([item_name])
    return result["dense"][0], result["sparse"][0]


@step_log("prepare_item_name_collection")
def prepare_item_name_collection() -> None:
    """Create item_name Milvus collection and indexes if absent."""
    milvus_client = milvus_gateway.client
    collection_name = milvus_gateway.item_name_collection
    if milvus_client.has_collection(collection_name=collection_name):
        return

    schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)
    schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=MILVUS_DEFAULT_VARCHAR_MAX_LENGTH)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=MILVUS_DEFAULT_VARCHAR_MAX_LENGTH)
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


@step_log("upsert_item_name")
def upsert_item_name(item_name: str, file_title: str, dense_vector: list[float], sparse_vector: dict[int, float]) -> None:
    """Delete any existing record for item_name and insert the latest vectors."""
    milvus_client = milvus_gateway.client
    prepare_item_name_collection()
    safe_item_name = escape_milvus_string(item_name)
    milvus_client.delete(
        collection_name=milvus_gateway.item_name_collection,
        filter=f"item_name == '{safe_item_name}'",
    )
    milvus_client.insert(
        collection_name=milvus_gateway.item_name_collection,
        data=[
            {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector,
            }
        ],
    )


@step_log("recognize_and_index_item_name")
def recognize_and_index_item_name(state: ImportGraphState) -> ImportGraphState:
    """Recognize item_name from chunks, update state, and index vectors in Milvus."""
    chunks, file_title = validate_chunks_and_title(state)
    context = build_document_context(chunks)
    item_name = recognize_item_name(context, file_title)
    state["item_name"] = item_name
    state["chunks"] = apply_item_name(chunks, item_name)
    dense_vector, sparse_vector = embed_item_name(item_name)
    upsert_item_name(item_name, file_title, dense_vector, sparse_vector)
    return state
