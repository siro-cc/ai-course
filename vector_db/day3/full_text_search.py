import os
from pymilvus import connections, utility
from langchain_core.documents import Document
from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_openai import OpenAIEmbeddings


os.environ["OPENAI_API_KEY"] = "sk-KBtZf2XM7w5FrW0qB8Bc95Ae928740E1A66e38C4F600B933"
os.environ["OPENAI_BASE_URL"] = "https://api.rcouyi.com/v1"
URI = 'http://38.76.197.154:19530'


# 1. Establish the global PyMilvus connection
connections.connect(alias="default", uri=URI)

# 2. Manually drop the collection to bypass the LangChain drop_old=True bug
collection_name = "LangChainCollection" # This is the default name LangChain uses
if utility.has_collection(collection_name, using="default"):
    print(f"Dropping existing collection: {collection_name}...")
    utility.drop_collection(collection_name, using="default")

docs = [
    Document(page_content="I like this apple", metadata={"category": "fruit"}),
    Document(page_content="I like swimming", metadata={"category": "sport"}),
    Document(page_content="I like dogs", metadata={"category": "pets"}),
]

# 3. Create the vectorstore WITHOUT drop_old=True
vectorstore = Milvus.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    builtin_function=BM25BuiltInFunction(),
    vector_field=["dense", "sparse"], # Reverted back to your original list format!
    collection_name=collection_name,
    connection_args={"uri": URI},
    drop_old=False, # <--- CRITICAL: Set to False to prevent the lazy-init crash
)

print(f"Vector fields: {vectorstore.vector_fields}")
results = vectorstore.similarity_search("Do I like apples?", k=1)
print(results)