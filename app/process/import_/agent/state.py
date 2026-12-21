from typing import TypedDict,Any
import copy

class ImportGraphState(TypedDict):

    # 12个属性
    task_id:str

    #输入文件和输出文件夹
    local_file_path:str # 输入的文件地址 str
    local_dir_path:str # 输出的文件的文件夹地址

    # 标记文件类型
    is_md_read_enabled:bool #是不是md
    is_pdf_read_enabled:bool # 是不是pdf

    # 存储对应类型的文件地址
    md_path:str # 专门存储md文件地址
    pdf_path:str # 专门存储pdf文件地址

    # 存储数据内容
    md_content:str  #md的文本内容，后续用于切割
    item_name:str  # 文件的唯一标识
    file_title:str  # 文件名 去掉后缀名

    # 切片后的数据
    chunks:list[dict[str,Any]] # 切片内容
    embeddings_content:list[dict[str,Any]] # 装生成向量的切片内容 稠密和稀疏


# 定义了一个对象模板 赋予少量的默认值
graph_default_state: ImportGraphState = {
    "task_id": "",
    "is_pdf_read_enabled": False,
    "is_md_read_enabled": False,
    "local_dir": "",
    "local_file_path": "",
    "pdf_path": "",
    "md_path": "",
    "file_title": "",
    "md_content": "",
    "chunks": [],
    "item_name": "",
    "embeddings_content": [],
}


def create_default_state(**kwargs)->ImportGraphState:
    ## **kwargs 动态
    new_state:ImportGraphState = copy.deepcopy(graph_default_state)
    new_state.update(kwargs)
    return new_state

def get_default_state()->ImportGraphState:
    new_state:ImportGraphState = copy.deepcopy(graph_default_state)
    return new_state