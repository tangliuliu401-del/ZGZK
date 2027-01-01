from app.shared.model import generate_embeddings, get_bge_m3_ef
from app.shared.model.lm_utils import get_llm_client
from app.infra.config.providers import infra_config

class LLMProvider():

    # 大语言模型
    def chat(self,model:str|None=None,json_mode:bool = False):
        return get_llm_client(model=model,json_mode=json_mode)
    # 视觉模型
    def vision_chat(self,model:str|None=None):
        if not model:
            model = infra_config.llm.lv_model
        return get_llm_client(model=model,json_mode=False)

    def embedding_model(self):
        return get_bge_m3_ef()

    def embed_documents(self, texts: list[str]) -> dict:
        return generate_embeddings(texts)

    def generate_infra_embeddings(self,texts:list[str])->dict[str,list]:
        return generate_embeddings(texts)

llm_provider = LLMProvider()