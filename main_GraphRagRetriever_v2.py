'''
此部分代码实现知识图谱+rag混合检索
1、用户提问题
2、实体抽取
3、KG查询
4、RAG查询
5、将kg查询和rag查询送给LLM，生成答案
'''
import time
from langchain.prompts import PromptTemplate
from Models.LLM_Models import build_model
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False
from Models.model_utils import llm_generate
from main_vector_retriever import VectorRetriever
from main_GraphRetriever_v2 import KnowledgeGraphRetriever

class GraphRagRetriever:
    """
    GraphRAG检索器
    负责：
    1. 调用KG检索
    2. 调用RAG检索
    3. 融合结果
    4. 调用LLM回答
    """
    def __init__(self):
        self.kg = KnowledgeGraphRetriever()
        self.vector = VectorRetriever()

    def retrieve_rag_context(self, question, top_k=3):
        """
        RAG检索入口
        """
        return self.vector.retrieve_rag_context(
            question=question,
            top_k=top_k
    )

    def generate_answer(self, llm_model, question, kg_context, rag_context="") -> str:
        """kg+rag优化后的回答生成方法"""
        if not kg_context:
            kg_context = "未检索到知识图谱信息"

        if not rag_context:
            rag_context = "未检索到相关向量知识"

        answer_prompt = PromptTemplate(
             template="""
        你是一名知识问答助手。

        知识图谱检索结果：

        {kg_context}

        向量检索结果：

        {rag_context}

        用户问题：

        {question}

        要求：

        1. 优先使用知识图谱结果回答
        2. 当知识图谱信息不足时参考向量检索结果
        3. 不要编造事实
        4. 回答简洁准确
        """,
    input_variables=[
        "kg_context",
        "rag_context",
        "question"
    ]
        )

        prompt = answer_prompt.format(kg_context=kg_context,rag_context=rag_context, question=question)
        return llm_generate(llm_model=llm_model, prompt=prompt)
    
    def ask(self, question, llm_model, return_detail=False):

        total_start = time.time()

        #kg检索
        kg_result = self.kg.retrieve_kg_context(llm_model,question)

        #查向量库
        rag_result = self.retrieve_rag_context(question)

        #让LLM回答
        answer_start = time.time()
        answer = self.generate_answer(
            llm_model=llm_model,
            question=question,
            kg_context=kg_result["kg_context"],
            rag_context=rag_result["rag_context"]
        )
        answer_time = time.time() - answer_start
        
        total_time = time.time() - total_start

        if not return_detail:
            return {
                "answer":answer, 
                "graph_context":kg_result["kg_context"], 
                "vector_context":rag_result["rag_context"]
                }
        
        return {
            "answer": answer,
            "entity_extract_time": round(kg_result["entity_time"],2),
            "kg_retrieve_time": round(kg_result["kg_time"],2),
            "kg_totaltime":round(kg_result["kg_totaltime"],2),
            "vector_retrieve_time": round(rag_result["retrieve_time"],2),
            "answer_time": round(answer_time,2),
            "total_time": round(total_time,2)
        }


# ====================================
# Evaluate接口
# ====================================
llm_model = build_model(mode="ollama")

graphrag_retriever = GraphRagRetriever()

def ask_question(question,return_detail=False):
    """
    给evaluate调用
    """

    result = graphrag_retriever.ask(
    question=question,
    llm_model=llm_model,
    return_detail=return_detail
)

    return result


# 使用示例
if __name__ == "__main__":

    query = "支付宝是谁运营的"
    answer = ask_question(query,True)
    print(answer)
