from langchain.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from app.process.import_.agent.state import ImportGraphState
from pathlib import Path
from app.infra.llm.providers import llm_provider
from app.rag.import_.config import IMAGE_CONTEXT_CHAR_LENGTH, SUPPORTED_IMAGE_EXTENSIONS
from app.shared.runtime.logger import logger
import re
import base64
from app.shared.runtime.load_prompt import load_prompt
from app.shared.utils.rate_limit_utils import apply_api_rate_limit
from mimetypes import guess_type
from app.infra.object_storage.minio_gateway import minio_gateway, MinIOGateway
from minio import Minio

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

def image_reference_pattern(image_name: str) -> re.Pattern:
    """扫描和替换使用相同的匹配规则，避免跨过同一行的其他图片。"""
    return re.compile(r"!\[[^\]\n]*\]\([^)\n]*?" + re.escape(image_name) + r"[^)\n]*\)")


def scan_images_info(images_path_obj:Path,md_content:str)->list[tuple[str,Path,tuple[str,str]]]:
    generator = images_path_obj.iterdir()
    images_info_list:list[tuple[str,Path,tuple[str,str]]] = []
    for image_file_obj in generator:
        if image_file_obj.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            logger.debug(f"{image_file_obj.name}不是图片，跳过")
            continue
        image_name:str = image_file_obj.name
        match = image_reference_pattern(image_name).search(md_content)
        if not match:
            logger.debug(f"{image_name}没有在md_content被使用，跳过，进行下一张处理")
            continue
        start = match.start()
        end = match.end()
        pre_context:str = md_content[max(start-IMAGE_CONTEXT_CHAR_LENGTH,0):start]
        post_context:str = md_content[end:min(end+IMAGE_CONTEXT_CHAR_LENGTH,len(md_content))]
        images_info_list.append(
            (image_name,
             image_file_obj,
             (
                 pre_context,
                 post_context
             )
             ))
        logger.info(f"已经完成了{len(images_info_list)}张图片内容的匹配 ")
    return images_info_list

def summary_image_info(image_info:list[tuple[str,Path,tuple[str,str]]],root_folder:str)->dict[str,str]:
    images_summary:dict[str,str]={}
    vision_model = llm_provider.vision_chat()
    for image_name, image_path_obj, image_context in image_info:
        apply_api_rate_limit()
        # 3.3 封装模型提示词信息
        image_des:str = load_prompt("image_summary",image_content=image_context,root_folder=root_folder)
        image_type:str = guess_type(image_name)[0]
        image_base64:str =  base64.b64encode(image_path_obj.read_bytes()).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": image_des},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image_type};base64,{image_base64}"},
                },
            ]
        )
        chains = vision_model | StrOutputParser()
        summary:str = chains.invoke([message])
        images_summary[image_name] = summary
        logger.debug(f"图片：{image_name}已经通过视觉模型进行意图识别，结果为：{summary}")
    logger.info(f"已经完成{root_folder}文件夹中所有图片内容总结，总结内容对数长度为{len(images_summary)}")
    return images_summary

def upload_image_to_minio(image_info:list[tuple[str,Path,tuple[str,str]]],stem)->dict[str,str]:
    images_url:dict[str,str] = {}
    minio_client:Minio = minio_gateway.client
    objects:list = minio_client.list_objects(
        bucket_name=minio_gateway.bucket_name,
        prefix=minio_gateway.image_dir[1:] + "/" + stem,
        recursive=True,
    )
    if objects:
        delete_object_list = [DeleteObject(obj.object_name) for obj in objects]
        errors = minio_client.remove_objects(
            bucket_name=minio_gateway.bucket_name,
            delete_object_list=delete_object_list,
        )
        for error in errors:
            logger.warning(f"删除{stem}文件夹下的图片出现问题，问题：{error}")
    for image_name,image_path_obj,_ in image_info:
        try:
            minio_client.fput_object(
                bucket_name=minio_gateway.bucket_name,
                object_name= minio_gateway.image_dir + "/" + stem + "/" + image_name,
                file_path=str(image_path_obj),
                content_type=guess_type(image_name)[0],
            )
            url:str = minio_gateway.build_image_url(stem,image_name)
            images_url[image_name] = url
            logger.debug(f"{image_name}已经传递到了minio文件服务器，访问地址为：{url}")
        except Exception as e:
            logger.exception(f"{image_name}图书上传失败，跳过本次，进行下一张图片处理")
            continue
    logger.info(f"已经完成{stem}所有图片的上传，上传数量为:{len(images_url)}")
    return images_url


def format_image_alt(summary: str) -> str:
    """将模型摘要整理为单行 Markdown 图片说明。"""
    summary = re.sub(r"^\s*(?:\*\*)?图片标题\s*[:：](?:\*\*)?", "", summary)
    summary = " ".join(summary.split())
    return summary.replace("\\", "\\\\").replace("[", r"\[").replace("]", r"\]")


def replace_old_md_content(md_content: str,images_url: dict[str, str],images_summary: dict[str, str]) -> str:
    for image_name, url in images_url.items():
        summary = format_image_alt(images_summary.get(image_name, ""))
        image_re = image_reference_pattern(image_name)
        md_content = image_re.sub(lambda _: f"![{summary}]({url})", md_content)
    return md_content
def backup_md_return_path(md_content:str,md_path_obj:Path)->str:
    new_md_path_obj:Path = md_path_obj.with_name(f"{md_path_obj.stem}_new.md")
    new_md_path_obj.write_text(data=md_content,encoding="utf-8")
    return str(new_md_path_obj)


def enrich_markdown_images(state: ImportGraphState) -> ImportGraphState:
    md_content,md_path_obj,images_path_obj = validates_and_get_data(state)
    if not images_path_obj.is_dir() or not list(images_path_obj.iterdir()):
        logger.info(f"{md_path_obj}中没有引入任何图片，无需后续图片处理，直接跳转到下一个节点")
        return state
    images_info_list:list[tuple[str,Path,tuple[str,str]]] = scan_images_info(images_path_obj,md_content)
    images_summary:dict[str,str] = summary_image_info(images_info_list,md_path_obj.stem)
    images_url:dict[str,str] = upload_image_to_minio(images_info_list,md_path_obj.stem)
    new_md_content:str = replace_old_md_content(md_content,images_url,images_summary)
    new_md_path:str = backup_md_return_path(new_md_content,md_path_obj)
    state['md_path'] = new_md_path
    state['md_content'] = new_md_content

    return state
