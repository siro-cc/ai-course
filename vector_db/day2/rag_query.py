import json
import os

from pymilvus import MilvusClient

os.environ["OPENAI_API_KEY"] = "sk-KBtZf2XM7w5FrW0qB8Bc95Ae928740E1A66e38C4F600B933"
os.environ["OPENAI_BASE_URL"] = "https://api.rcouyi.com/v1"
from openai import OpenAI

openai_client = OpenAI()


def emb_text(text):
    return (
        openai_client.embeddings.create(input=text, model="text-embedding-3-small")
        .data[0]
        .embedding
    )


question = "How is data stored in milvus?"
milvus_client = MilvusClient(uri='http://38.76.197.154:19530', db_name='my_database')
collection_name = 'my_rag_collection'
search_res = milvus_client.search(collection_name=collection_name,
                                  data=[
                                      emb_text(question),
                                  ],
                                  limit=3,
                                  search_params={"metric_type": "IP", "params": {}},
                                  output_fields=["text"])

retrieved_lines_with_distances = [
    (res["entity"]["text"], res["distance"]) for res in search_res[0]
]
# print(json.dumps(retrieved_lines_with_distances, indent=2))
context = "\n".join(
    [line_with_distance[0] for line_with_distance in retrieved_lines_with_distances]
)
print(context)
SYSTEM_PROMPT = """
Human: You are an AI assistant. You are able to find answers to the questions from the contextual passage snippets provided.
"""
USER_PROMPT = f"""
Use the following pieces of information enclosed in <context> tags to provide an answer to the question enclosed in <question> tags.
<context>
{context}
</context>
<question>
{question}
</question>
"""

response = openai_client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ],
)
print(response.choices[0].message.content)
