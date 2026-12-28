from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.config import CHUNK_SIZE, CHUNK_OVERLAP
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
        logger.warning(f"file_title为空,给与默认值:{file_title},业务继续!")
    return md_content,file_title,md_path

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

        if line.startswith("```") or line.startswith("```"):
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
            "paraent_title":title,
            "title":f"{title}_{index}",
            "part":index,
            "content":pre_fix+chunk_content,
        }
        current_title_chunks.append(sub_chunk)
    logger.info(f"已经完成{title}的内容切割，切割数量为：{len(current_title_chunks)}")
    return current_title_chunks
def _content_merge(final_chunks:list[dict[str,Any]]) -> list[dict[str,Any]]:
    pass







def split_document(state: ImportGraphState) -> ImportGraphState:
    md_content,file_title,md_path = validates_and_get_data(state)
    return state