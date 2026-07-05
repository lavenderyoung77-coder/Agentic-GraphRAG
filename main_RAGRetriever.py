'''
纯rag查询
'''
from main_vector_retriever import VectorRetriever

retriever = VectorRetriever()

query = input("请输入问题：")

docs = retriever.search(
    query,
    top_k=3
)

print("\n===== 检索到的知识 =====")

for doc in docs:
    print(doc)