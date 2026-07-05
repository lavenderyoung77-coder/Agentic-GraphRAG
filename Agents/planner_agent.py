'''
问题分析，分析问题，分析问题是否需要详细改写，分析需要改写的问题数量
'''
from langchain.prompts import PromptTemplate
import json


class PlannerAgent:

    def __init__(self, llm):

        self.llm = llm

        self.prompt = PromptTemplate(
            input_variables=["question"],
            template="""
你是一个Agent Planner。

分析用户问题。

返回JSON：

{{
    "question_type":"",
    "need_rewrite":true,
    "rewrite_num":3
}}

question_type只能是：

fact
comparison
summary
reasoning
list
other

如果问题包含：

有哪些
哪些
列举
举例
包括什么

则归类为 list

规则：

1. fact:
   need_rewrite=true

2. comparison:
   need_rewrite=true

3. reasoning:
   need_rewrite=true

4. summary:
   need_rewrite=false
   rewrite_num=1

5. list:
   need_rewrite=false
   rewrite_num=1

6. other:
   need_rewrite=false
   rewrite_num=1



用户问题：

{question}

只返回JSON。
"""
        )

    def plan(self, question):

        prompt = self.prompt.format(
            question=question
        )

        response = self.llm.invoke(prompt)

        try:
            result = json.loads(response.content)
        except:
            result = {
                "question_type": "fact",
                "need_rewrite": False,
                "rewrite_num": 1
            }

        return result