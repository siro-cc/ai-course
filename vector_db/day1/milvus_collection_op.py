from pymilvus import connections, MilvusClient
from pymilvus.orm import db

conn = connections.connect(host="38.76.197.154", port=19530)

client = MilvusClient(uri='http://38.76.197.154:19530', db_name='my_database')

db.using_database("my_database")

# 判断是否存在
if not client.has_collection(collection_name="demo_collection"):
    # 创建
    client.create_collection(
        collection_name="demo_collection",
        dimension=768,  # The vectors we will use in this demo has 768 dimensions
    )

print(client.list_collections())

print(client.describe_collection(collection_name="demo_collection"))

print(db.list_database())
client.load_collection(
    collection_name="demo_collection",
    replica_number=1
    # Number of replicas to create on query nodes. Max value is 1 for Milvus Standalone, and no greater than `queryNode.replicas` for Milvus Cluster.
)

res = client.get_load_state(collection_name="demo_collection")

print(res)

client.release_collection(collection_name="demo_collection")

client.drop_collection(collection_name="demo_collection")
