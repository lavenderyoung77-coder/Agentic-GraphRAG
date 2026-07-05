'''
检索可能会有一些无关内容，本部分负责将检索中无关的内容过滤掉
'''
from langchain.prompts import PromptTemplate


class ContextFilterAgent:
    """
    Context Filter Agent

    功能：
    1. 接收用户问题
    2. 接收检索上下文

    过滤掉无关内容

    保留：

    - 与问题直接相关
    - 能帮助回答问题

    的上下文

    用于减少RAG噪声
    """

    def __init__(self, llm):

        self.llm = llm

        self.prompt = PromptTemplate(
            input_variables=[
                "question",
                "context"
            ],

            template="""
你是一个RAG系统中的 Context Filter Agent。

任务：

根据用户问题，

从检索内容中筛选：

真正有帮助的内容。

删除：

- 无关内容
- 重复内容
- 噪声内容

------------------

用户问题：

{question}

------------------

检索内容：

{context}

------------------

要求：

1. 只保留和问题相关内容

2. 删除明显无关内容

3. 保持原文

4. 不要总结

5. 不要解释

直接返回过滤后的内容。
"""
        )

    def filter_context(
        self,
        question,
        context
    ):
        """
        Context Filtering

        Parameters
        ----------
        question : str

        context : str

        Returns
        -------
        str
            过滤后的上下文
        """

        prompt = self.prompt.format(
            question=question,
            context=context
        )

        response = self.llm.invoke(prompt)

        return response.content