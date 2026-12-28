import time
from app.process.import_.agent.state import ImportGraphState
from pathlib import Path
from app.rag.import_.config import MINERU_MODEL_VERSION, MINERU_DOWNLOAD_TIMEOUT_SECONDS, MINERU_POLL_TIMEOUT_SECONDS, \
    MINERU_POLL_INTERVAL_SECONDS
from app.shared.runtime.logger import logger,PROJECT_ROOT
from app.infra.config.providers import infra_config
import requests
import shutil # shell utils

def validates_pdf_paths(state: ImportGraphState)->tuple[Path,Path]:
    pdf_path:str = state.get("pdf_path")
    local_dir:str = state.get("local_dir")
    if not pdf_path:
        logger.error(f"pdf_path地址为空，业务无法继续，提前终止")
        raise ValueError(f"pdf_path地址为空，业务无法继续，提前终止")
    if not local_dir:
        local_dir = PROJECT_ROOT /"output"
        logger.warning(f"local_dir没有赋予默认值，配置默认输出地址为:{local_dir},业务继续进行")
        state["local_dir"] = str(local_dir)
    pdf_path_obj:Path = Path(pdf_path)
    local_dir_obj:Path = Path(local_dir)
    if not pdf_path_obj.is_file():
        logger.error(f"pdf_path路径地址为：{pdf_path},但是检测没有真实对应到文件，业务无法继续，提前终止！")
        raise FileNotFoundError(f"pdf_path路径地址为：{pdf_path},但是检测没有真实对应到文件，业务无法继续，提前终止！")
    if not local_dir_obj.is_dir():
        logger.warning(f"local_dir路径地址为：{local_dir},但是没有具体的文件夹，直接创建对应的文件夹，业务继续进行")
        local_dir_obj.mkdir(parents=True,exist_ok=True)
    return pdf_path_obj,local_dir_obj

def apply_mineru_get_upload_url(pdf_file_name:str)->tuple[str,str]:
    token = infra_config.mineru.api_key
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files":[
            {"name":pdf_file_name}
        ],
        "model_version":MINERU_MODEL_VERSION
    }
    url = f"{infra_config.mineru.base_url}/file-urls/batch"
    response = requests.post(
        url = url,
        headers=header,
        json=data,
        timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS
    )
    status_code = response.status_code
    if status_code != 200:
        logger.error(f"向minerU服务器申请解析地址，但是出现网络异常，状态码为：{status_code},业务无法继续，提前终止")
        raise RuntimeError(f"向minerU服务器申请解析地址，但是出现网络异常，状态码为：{status_code},业务无法继续，提前终止")

    response_json=response.json()
    code = response_json.get("code",-1)
    if code!=0:
        logger.error(f"向minerU服务器申请解析地址，业务状态码为：{code}，请求失败。业务无法继续进行，提前终止")
        raise RuntimeError(f"向minerU服务器申请解析地址，业务状态码为：{code}，请求失败。业务无法继续进行，提前终止")

    json_data = response_json.get("data", {})
    batch_id:str = json_data.get("batch_id")
    upload_file_url:str = json_data.get("file_urls")[0]
    return batch_id,upload_file_url

def upload_file_to_url(upload_url:str,pdf_path_obj:Path)->None:
    data = pdf_path_obj.read_bytes()
    #response = requests.put(url=upload_url,data=data,timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS)
    with requests.Session() as session:
       session.trust_env=False
       response = session.put(url=upload_url,data=data,timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS)

    status_code = response.status_code
    if status_code != 200:
        logger.error(f"向：{upload_url}地址上传文件，网络状态失败：{status_code},业务无法继续，提前终止")
        raise RuntimeError(f"向：{upload_url}地址上传文件，网络状态失败：{status_code},业务无法继续，提前终止")

def poll_mineru_zip_url(batch_id:str)->str:
    max_timeout = MINERU_POLL_TIMEOUT_SECONDS
    interval_time = MINERU_POLL_INTERVAL_SECONDS
    start_time = time.time()

    url = f"{infra_config.mineru.base_url}/extract-results/batch/{batch_id}"
    header = {
         "Content-Type": "application/json",
         "Authorization": f"Bearer {infra_config.mineru.api_key}"
    }
    while True:
        if time.time() - start_time > max_timeout:
             logger.error(f"轮询获取解析结果时间超时，等待时间为：{time.time() - start_time}，最大等待时间为：{max_timeout}，业务无法继续，提前终止")
             raise TimeoutError(f"轮询获取解析结果时间超时，等待时间为：{time.time() - start_time}，最大等待时间为：{max_timeout}，业务无法继续，提前终止")
        response = requests.get(url=url,headers = header,timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS)
        status_code = response.status_code
        if status_code != 200:
            if 500<=status_code<600:
                logger.warning(f"轮询获取解析结果，出现服务器异常，状态码为：{status_code},稍后重试")
                time.sleep(interval_time) #线程休眠
                continue
            logger.error(f"轮询获取解析结果，出现异常，状态码为：{status_code},异常不可修复和尝试，业务无法继续，提前终止")
            raise RuntimeError(f"轮询获取解析结果，出现异常，状态码为：{status_code},异常不可修复和尝试，业务无法继续，提前终止")
        json_data = response.json()
        code = json_data.get("code",-1)
        if code!=0:
            logger.error(f"轮询获取解析结果，业务状态出现异常，code为：{code},异常不可修复和尝试，业务无法继续，提前终止")
            raise RuntimeError(f"轮询获取解析结果，业务状态出现异常，code为：{code},异常不可修复和尝试，业务无法继续，提前终止")
        result = json_data.get("data",{}).get("extract_result",[])[0]
        state = result.get("state")
        if state == "done":
            # 解析完成了
            full_zip_url:str = result.get("full_zip_url")
            logger.info(f"完成文件内容解析，获取下载地址为：{full_zip_url}")
            return full_zip_url
        elif state == "failed":
            # 解析失败了
            err_msg = result.get("err_msg", "未知原因")
            logger.error(f"文件解析失败，原因：{err_msg}，业务无法继续，提前终止")
            raise RuntimeError(f"文件解析失败，原因：{err_msg}，业务无法继续，提前终止")
        else:
            # 正在解析中
            logger.info(f"文件正在解析中，当前状态为{state},稍后重试")
            time.sleep(interval_time)
            continue
def download_and_extract_md(zip_file_url:str,local_dir_obj:Path,stem:str)->str:
    response = requests.get(zip_file_url,timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS)
    status_code = response.status_code
    if status_code != 200:
        logger.error(f"从:{zip_file_url}下载文件出现网络异常，状态码为：{status_code}，业务无法继续，提前终止")
        raise RuntimeError(f"从:{zip_file_url}下载文件出现网络异常，状态码为：{status_code}，业务无法继续，提前终止")
    zip_file_obj:Path = local_dir_obj/f"{stem}_result.zip"
    data = response.content
    zip_file_obj.write_bytes(data)
    zip_file_dir:Path = local_dir_obj/stem
    if zip_file_dir.is_dir():
        shutil.rmtree(zip_file_dir) # 递归删除 删除自己内部的文件，也会删除自己本身
    zip_file_dir.mkdir(parents=True,exist_ok=True)
    # 参数1 要解压的文件Path对象或者字符串对象
    # 参数2 要解压到哪个文件夹地址
    shutil.unpack_archive(zip_file_obj,zip_file_dir)
    md_list:list[Path] = list(zip_file_dir.rglob("*.md"))
    if not md_list:
        logger.error(f"已经将文件解压到了{zip_file_dir}文件夹，但是内部没有md文件，业务无法继续，提前终止")
        raise RuntimeError(f"已经将文件解压到了{zip_file_dir}文件夹，但是内部没有md文件，业务无法继续，提前终止")
    for md_file in md_list:
        if md_file.stem == stem:
            logger.info(f"解压后直接存在原文件名{md_file.name}对应的md文件，无需重命名，直接返回即可")
            return str(md_file)
    target_md_obj:Path | None =None
    for md_file in md_list:
        if md_file.stem == "full":
            target_md_obj = md_file
            break
    if target_md_obj:
        new_target_md_obj:Path = target_md_obj.with_name(f"{stem}.md")
        new_md_obj:Path = target_md_obj.rename(new_target_md_obj)
        logger.info(f"已经完成full.md重命名，新的文件地址为:{new_md_obj}")
        return str(new_md_obj)
    else:
        logger.error(f"解压后的文件夹中存在{len(md_list)}个md文件，但是没有叫原文件名{stem}/full.md文件，也无法确定哪个文件，业务无法继续，提前终止")
        raise RuntimeError(f"解压后的文件夹中存在{len(md_list)}个md文件，但是没有叫原文件名{stem}/full.md文件，也无法确定哪个文件，业务无法继续，提前终止")




def parse_pdf_to_markdown(state: ImportGraphState) -> ImportGraphState:
    pdf_path_obj,local_dir_obj=validates_pdf_paths(state)
    batch_id,upload_file_url = apply_mineru_get_upload_url(pdf_path_obj.stem)
    upload_file_to_url(upload_file_url,pdf_path_obj)
    full_zip_url:str = poll_mineru_zip_url(batch_id)
    md_path:str = download_and_extract_md(full_zip_url,local_dir_obj,pdf_path_obj.stem)
    state['md_path'] = md_path
    state['md_content'] = Path(md_path).read_text(encoding="utf-8")

    return state