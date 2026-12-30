from pathlib import Path
from typing import Any
import json

from pymilvus import MilvusClient, DataType

from app.infra.vectorstore.milvus_gateway import milvus_gateway
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from app.infra.llm.providers import llm_provider
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import ITEM_NAME_RECOGNITION_CHUNKS_TOP_K
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger

def validate_and_get_data(state:ImportGraphState)->tuple[str,list[dict[str,Any]]]:
    file_title:str = state.get("file_title")
    chunks:list[dict[str,Any]] = state.get("chunks")
    md_path:str = state.get("md_path")
    if not chunks:
        if md_path and Path(md_path).is_file():
            json_file_obj:Path = Path(md_path).parent / "chunks.json"
            if json_file_obj.is_file():
                chunks = json.loads(json_file_obj.read_text(encoding = "utf-8"))
        if not chunks:
            logger.error(f"chunks没有内容，读取备份文件也没有读取到，业务无法继续，提取终止")
            raise ValueError(f"chunks没有内容，读取备份文件也没有读取到，业务无法继续，提取终止")
        state["chunks"] = chunks
    if not file_title:
        file_title = "default_title"
        state["file_title"] = file_title
    return file_title,chunks
def call_llm_item_name_recognition(chunks:list[dict[str,Any]],file_title:str) -> str:
    llm_client = llm_provider.chat(json_mode = False)
    context:str = ""
    for chunk in chunks[:ITEM_NAME_RECOGNITION_CHUNKS_TOP_K]:
        context += f"父标题：{chunk.get('parent_title')},第{chunk.get('part')}部分,内容为：{chunk.get('content')}\n"
    system_prompt:str = load_prompt("product_recognition_system")
    recognition_prompt:str = load_prompt("item_name_recognition",file_title = file_title,context = context)
    messages = [
        SystemMessage(content = system_prompt),
        HumanMessage(content = recognition_prompt),
    ]
    chains = llm_client | StrOutputParser()
    item_name:str = chains.invoke(messages)
    if not item_name:
        logger.warning(f"没有识别到item_name，给予了file_title对应的默认值:{file_title}")
        item_name:str = file_title
    return item_name
def item_name_embedding(item_name:str)->tuple[list,dict]:
    result = llm_provider.generate_infra_embeddings([item_name])
    dense_vector = result['dense'][0]
    sparse_vector = result['sparse'][0]
    return dense_vector,sparse_vector
def prepared_item_name_collection():
    milvus_client:MilvusClient = milvus_gateway.client
    has:bool = milvus_client.has_collection(collection_name=milvus_gateway.item_name_collection)
    if has:
        logger.info(f"{milvus_gateway.item_name_collection}已经存在，无需创建，直接返回")
        return
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_collection=True,
    )
    schema.add_field(filed_name = "pk",datatype=DataType.INT64,nullable=False,is_primary=True)
    schema.add_field(filed_name = "file_title",datatype=DataType.VARCHAR,max_length=600)
    schema.add_field(filed_name = "item_name",datatype=DataType.VARCHAR,max_length=600)
    schema.add_field(filed_name = "dense_vector",datatype=DataType.FLOAT_VECTOR,dim = 1024)
    schema.add_field(filed_name = "sparse_vector",datatype=DataType.SPARSE_FLOAT_VECTOR)
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name = "dense_vector",
            index_type = "HNSW",
        index_name = "dense_vector_index",
        metric_type = "cosine",
        index_params = {
            "M":64,
            "efConstruction":100,
        }
    )
    index_params.add_index(
        field_name = "sparse_vector",
        index_type = "SPARSE_INVERTED_INDEX",
        index_name= "sparse_vector_index",
        metric_type = "IP",
        index_params = {
            "inverted_index_algo":"SINDI",

        }
    )
    milvus_client.create_collection(
        collection_name=milvus_gateway.item_name_collection,
        schema=schema,
        index_params=index_params  ,
    )
    milvus_client.load_collection(
        collection_name=milvus_gateway.item_name_collection,
    )
def insert_item_name_collection(item_name,dense_vector,sparse_vector,file_title):
    milvus_client:MilvusClient = milvus_gateway.client
    result = milvus_client.delete(
        collection_name=milvus_gateway.item_name_collection,
        filter = f"file_title=='{file_title}'",
    )
    logger.debug(f"已经完成数据删除，删除条数为：{result.get('delete_count')}")
    data:dict = {
        "file_title":file_title,
        "item_name":item_name,
        "dense_vector":dense_vector,
        "sparse_vector":sparse_vector,
    }
    insert_result = milvus_client.insert(
        collection_name=milvus_gateway.item_name_collection,
        data = [data],
    )
    logger.info(f"完成了{item_name}数据插入，影响条数为{insert_result.get('insert_count')}")
def improve_chunks_item_name(chunks,item_name):
    for chunk in chunks:
        chunk['item_name'] = item_name

def recognize_and_index_item_name(state: ImportGraphState) -> ImportGraphState:
    file_title,chunks = validate_and_get_data(state)
    item_name:str = call_llm_item_name_recognition(chunks,file_title)
    dense_vector,sparse_vector = item_name_embedding(item_name)
    prepared_item_name_collection()
    insert_item_name_collection(item_name,dense_vector,sparse_vector,file_title)
    improve_chunks_item_name(chunks,item_name)
    state['item_name'] = item_name
    state['chunks'] = chunks
    return state