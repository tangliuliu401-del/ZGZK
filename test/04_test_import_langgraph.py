from app.process.import_.agent.main_graph import import_graph_app
from app.process.import_.agent.state import create_default_state,ImportGraphState
from app.shared.runtime.logger import logger
import json

"""
json python数据 和 json字符串相互转换
"""
# 动态测试 [graph stream / invoke]
# 创建一个对应的state task_id local_file_path = 解析文件地址
state:ImportGraphState = create_default_state(task_id="007",local_file_path="xxx.md")
logger.info(f"开始进行动态执行测试，测试步数:\n{json.dumps(state,indent=4,ensure_ascii=False)}")
result_state = import_graph_app.invoke(input=state)
logger.info(f"完成动态执行测试，测试结果：{result_state}")
# 静态测试 写不写业务都无所谓，根据图的节点和边就可以静态测试图的结构
import_graph_app.get_graph().print_ascii()