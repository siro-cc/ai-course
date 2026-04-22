import os

from pymilvus.client.types import ConsistencyLevel

os.environ["OPENAI_API_KEY"] = "sk-KBtZf2XM7w5FrW0qB8Bc95Ae928740E1A66e38C4F600B933"
os.environ["OPENAI_BASE_URL"] = "https://api.rcouyi.com/v1"
from glob import glob

text_lines = []

for file_path in glob(os.path.join("/home/osboxes/Downloads/milvus_docs/en/faq/", "*.md"), recursive=True):
    with open(file_path, "r") as f:
        file_text = f.read()

    text_lines += file_text.split("#")

from openai import OpenAI

openai_client = OpenAI()


def emb_text(text):
    return (
        openai_client.embeddings.create(input=text, model="text-embedding-3-small")
        .data[0]
        .embedding
    )


test_embedding = emb_text(text_lines[0])
embedding_dim = len(test_embedding)
print(embedding_dim)
print(test_embedding[:10])

from pymilvus import MilvusClient

milvus_client = MilvusClient(uri='http://38.76.197.154:19530', db_name='my_database')
collection_name = "my_rag_collection"
if milvus_client.has_collection(collection_name):
    milvus_client.drop_collection(collection_name)

milvus_client.create_collection(
    collection_name=collection_name,
    dimension=embedding_dim,
    metric_type="IP",
    consistency_level=ConsistencyLevel.Bounded,
)

from tqdm import tqdm

data = []
for i, line in enumerate(tqdm(text_lines, desc="Creating embeddings")):
    data.append({"id": i, "vector": emb_text(line), "text": line})

milvus_client.insert(collection_name, data)
