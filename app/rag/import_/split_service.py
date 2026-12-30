import json

from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_MIN, CHUNK_MAX_SIZE
from app.shared.runtime.logger import logger
from pathlib import Path
from typing import Any
import re
from langchain_text_splitters import  RecursiveCharacterTextSplitter

def validates_and_get_data(state:ImportGraphState) -> tuple[str,str,Path]:
    # 1.1 获取相关参数 md_content / file_title /  md_path
    md_content:str = state.get("md_content")
    md_path   :str = state.get("md_path")
    file_title:str = state.get("file_title")
    # 1.2 非空校验
    if not md_path:
        logger.error(f"md_path执行的md文件为空,业务无法继续,提前终止!!")
        raise ValueError(f"md_path执行的md文件为空,业务无法继续,提前终止!!")
    md_path_obj:Path = Path(md_path)
    if not md_path_obj.is_file():
        logger.error(f"md_path地址为:{md_path},但是没有对应的文件!业务无法继续,提前终止!!")
        raise FileNotFoundError(f"md_path地址为:{md_path},但是没有对应的文件!业务无法继续,提前终止!!")
    if not md_content:
        md_content = md_path_obj.read_text(encoding="utf-8")
        if not md_content:
            logger.error(f"md_content为空,读取md_path依然为空,业务无法继续,提前终止!!")
            raise ValueError(f"md_content为空,读取md_path依然为空,业务无法继续,提前终止!!")
        state['md_content'] = md_content
    if not file_title:
        file_title = md_path_obj.stem
        state['file_title'] = file_title
        logger.warning(f"file_title为空,给与默认值:{file_title},业务继续!")
    return md_content,file_title,md_path_obj

def document_split_by_title(md_content:str)->list[dict[str,Any]]:
    chunks_title:list[dict[str,Any]] = []
    current_title:str|None = None
    current_title_lines:list[str] = []
    is_code:bool = False
    md_lines:list[str] = md_content.split("\n")
    title_re = re.compile(r"^\s*#{1,6}\s.+")
    for line in md_lines:

        line = line.strip() # 去空格
        if not line:
            # 去空行和去空格
            logger.debug(f"当前行为空行， 跳出进行下一行")
            continue
        logger.debug(f"当前行为有内容的正常行，正常进行处理")

        if line.startswith("```") or line.startswith("~~~"):
            current_title_lines.append(line)
            is_code = not is_code
            continue

        match = title_re.match(line)
        if not is_code and match:
            if current_title and len(current_title_lines)>1:
                chunks_title.append({
                    "title":current_title,
                    "content":"\n".join(current_title_lines)
                }
                )
            if not current_title and len(current_title_lines)>0:
                current_title_lines.append(line)
                current_title = line
                continue
            current_title = line
            current_title_lines = [line]
        else:
            current_title_lines.append(line)
    if current_title and len(current_title_lines) > 1:
        chunks_title.append({
            "title": current_title,
            "content": "\n".join(current_title_lines)
        }
        )
    if not chunks_title and current_title_lines:
        chunks_title.append({
            "title": "default",
            "content": "\n".join(current_title_lines)
        })
    logger.info(f"将文档切割了{len(chunks_title)}块")
    return chunks_title

def improve_chunk_size(chunks:list[dict[str,Any]]) -> list[dict[str,Any]]:
    logger.info(f"没有切割，也没有合并的原始数据长度:{len(chunks)}")
    final_chunks:list[dict[str,Any]] = []
    for chunk in chunks:
        if len(chunk.get("content"))>600:
            final_chunks.extend(_content_split(chunk))
        else:
            final_chunks.append(chunk)
    logger.info(f"按标题切割，但是没有合并的数据长度:{len(final_chunks)}")
    final_chunks = _content_merge(final_chunks)
    logger.info(f"按标题切割，也进行了合并的数据长度:{len(final_chunks)}")
    return final_chunks


def _content_split(chunk:dict[str,Any]) -> list[dict[str,Any]]:
    current_title_chunks:list[dict[str,Any]] = []
    content:str = chunk.get("content")
    title:str = chunk.get("title")
    content = content[len(title)+1:]
    pre_fix:str = title+"\n"
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n","\n","。","!","？","；"],
        chunk_size=CHUNK_SIZE - len(pre_fix),
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunk_list:list[str] = text_splitter.split_text(content)
    for index,chunk_content in enumerate(chunk_list,start=1):
        sub_chunk = {
            "parent_title":title,
            "title":f"{title}_{index}",
            "part":index,
            "content":pre_fix+chunk_content,
        }
        current_title_chunks.append(sub_chunk)
    logger.info(f"已经完成{title}的内容切割，切割数量为：{len(current_title_chunks)}")
    return current_title_chunks
def _content_merge(final_chunks:list[dict[str,Any]]) -> list[dict[str,Any]]:
    chunks:list[dict[str,Any]] = []
    base_chunk:dict[str,Any] = None
    logger.info(f"合并前的数据长度：{len(final_chunks)}")
    for next_chunk in final_chunks:
        if not base_chunk:
            base_chunk = next_chunk
            continue
        if len(base_chunk.get("content"))<CHUNK_MIN:
            if base_chunk.get("parent_title") and base_chunk.get("parent_title")==next_chunk.get("parent_title"):
                if (len(base_chunk.get("content"))+len(next_chunk.get("content")))<=CHUNK_MAX_SIZE:
                    base_chunk["content"] = base_chunk.get("content") + "\n" + next_chunk.get("content")
                else:
                    chunks.append(base_chunk)
                    base_chunk = next_chunk
            else:
                chunks.append(base_chunk)
                base_chunk = next_chunk
        else:
            chunks.append(base_chunk)
            base_chunk = next_chunk
    if base_chunk:
        chunks.append(base_chunk)
    logger.info(f"合并后的数据长度：{len(chunks)}")
    return chunks
def append_chunk_meta_data(chunks:list[dict[str,Any]],file_title:str):
    for chunk in chunks:
        chunk['file_title'] = file_title
        if "part" not in chunk:
            chunk['part'] = 1
        if "parent_title" not in chunk:
            chunk['parent_title'] = chunk["title"]
    logger.info(f"完成所有chunk的元数据补充")
def backup_chunks_json(chunks,md_path_obj:Path):
    chunks_json_obj:Path = md_path_obj.parent / "chunks.json"
    chunks_json_obj.write_text(data=json.dumps(chunks,indent=4,ensure_ascii=False),encoding='utf-8')
    logger.info(f"已经完成{md_path_obj.name}对应切块内容的备份")

def split_document(state: ImportGraphState) -> ImportGraphState:
    md_content,file_title,md_path_obj = validates_and_get_data(state)
    title_chunks:list[dict[str,Any]] = document_split_by_title(md_content)
    chunks:list[dict[str,Any]] = improve_chunk_size(title_chunks)
    append_chunk_meta_data(chunks,file_title)
    backup_chunks_json(chunks,md_path_obj)
    state["chunks"] = chunks
    return state