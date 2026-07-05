'''
负责由kg检索结果和rag检索结果生成最终答案
'''
from langchain.prompts import PromptTemplate


class AnswerAgent:
    """
    Answer Agent

    功能：
    1. 接收 Graph Tool 检索结果
    2. 接收 Vector Tool 检索结果
    3. 融合证据
    4. 生成最终答案
    """

    def __init__(self, llm):

        self.llm = llm

        self.prompt = PromptTemplate(
            input_variables=[
                "question",
                "graph_context",
                "vector_context"
            ],
            template="""
你是一个专业知识问答助手。

用户问题：

{question}

====================

知识图谱检索结果：

{graph_context}

====================

向量检索结果：

{vector_context}

====================

要求：

1. 优先采用知识图谱结果

2. 当图谱信息不足时参考向量结果

3. 不允许编造事实

4. 如果无法回答，明确说明

5. 回答要自然流畅

请生成最终答案：
"""
        )

    def generate_answer(
        self,
        question,
        graph_context,
        vector_context
    ):

        prompt = self.prompt.format(
            question=question,
            graph_context=graph_context,
            vector_context=vector_context
        )

        response = self.llm.invoke(prompt)

        return response.content