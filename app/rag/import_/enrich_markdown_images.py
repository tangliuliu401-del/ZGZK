from app.process.import_.agent import state
from app.process.import_.agent.state import ImportGraphState
from pathlib import Path
from app.shared.runtime.logger import logger


def validates_and_get_data(state: ImportGraphState)->tuple[str,Path,Path]:
    md_path:str = state.get("md_path")
    if not md_path:
        logger.error(f"md_path内容为空，业务无法继续，提前终止")
        raise ValueError(f"md_path内容为空，业务无法继续，提前终止")
    md_path_obj:Path = Path(md_path)
    if not md_path_obj.is_file():
        logger.error(f"md_path地址有值：{md_path}，但没有对应文件，业务无法继续，提前终止")
        raise FileNotFoundError(f"md_path地址有值：{md_path}，但没有对应文件，业务无法继续，提前终止")
    md_content:str = md_path_obj.read_text(encoding="utf-8")
    state["md_content"] = md_content
    images_path_obj:Path = md_path_obj.parent/"images"
    return md_content, md_path_obj,images_path_obj


def enrich_markdown_images(state: ImportGraphState) -> ImportGraphState:

    return state