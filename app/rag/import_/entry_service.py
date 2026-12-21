from pathlib import Path

from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.logger import  logger
import os


def resolve_input_file(state: ImportGraphState) -> ImportGraphState:
    local_file_path:str = state.get("local_file_path")

    if not local_file_path:
        logger.error(f"local_file_path为空，业务无法继续进行，提前终止")
        raise ValueError(f"local_file_path为空，业务无法继续进行，提前终止")
    if local_file_path.lower().endswith(".md"):
        state['is_md_read_enabled']=True
        state['is_pdf_read_enabled']=False
        state['md_path'] = local_file_path
    elif local_file_path.lower().endswith(".pdf"):
        state['is_md_read_enabled'] = False
        state['is_pdf_read_enabled'] = True
        state['pdf_path'] = local_file_path
    else:
        return state

    local_file_obj:Path = Path(local_file_path)
    file_title:str = local_file_obj.stem
    state['file_title'] = file_title
    return state