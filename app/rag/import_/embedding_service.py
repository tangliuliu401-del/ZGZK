"""Chunk embedding service for dense and sparse BGE-M3 vectors."""
from app.infra.llm import llm_provider
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import EMBEDDING_BATCH_SIZE
from app.shared.runtime.logger import logger, step_log


@step_log("require_chunks")
def require_chunks(state: ImportGraphState) -> list[dict]:
    """Validate and return chunks from import state."""
    chunks = state.get("chunks", [])
    if not chunks:
        logger.error("chunks为空,无法继续业务处理!")
        raise ValueError("chunks为空,无法继续业务处理!")
    return chunks


@step_log("embed_chunks")
def embed_chunks(chunks: list[dict], *, step: int = EMBEDDING_BATCH_SIZE) -> list[dict]:
    """Batch-encode chunks into dense and sparse vectors."""
    chunks_vector: list[dict] = []
    total = len(chunks)
    for index in range(0, total, step):
        try:
            step_chunks = chunks[index:index + step]
            vector_str_list: list[str] = []
            for item in step_chunks:
                item_name = item.get("item_name")
                content = item.get("content", "")
                vector_str_list.append(f"主体:{item_name},内容:{content}" if item_name else content)
            result = llm_provider.embed_documents(vector_str_list)
            for i, chunk in enumerate(step_chunks):
                chunk_new = chunk.copy()
                chunk_new["dense_vector"] = result["dense"][i]
                chunk_new["sparse_vector"] = result["sparse"][i]
                chunks_vector.append(chunk_new)
        except Exception as exc:
            logger.warning(f"index={index}步骤,发生错误,跳过,继续生成向量!!,错误信息:{str(exc)}")
            continue
    return chunks_vector


@step_log("generate_chunk_embeddings")
def generate_chunk_embeddings(state: ImportGraphState) -> ImportGraphState:
    """Generate dense and sparse embeddings for chunks and update state."""
    embedded_chunks = embed_chunks(require_chunks(state))
    state["chunks"] = embedded_chunks
    state["embeddings_content"] = embedded_chunks
    return state
