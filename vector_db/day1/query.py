from pymilvus import MilvusClient

client = MilvusClient(uri='http://38.76.197.154:19530', db_name='my_database')

client.use_database('my_database')
res = client.query(
    collection_name='quick_setup',
    partition_names=["partitionA"],
    output_fields=["count(*)"], # 计数
)

print(res)