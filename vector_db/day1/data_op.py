from pymilvus import MilvusClient

client = MilvusClient(uri='http://38.76.197.154:19530', db_name='my_database')

if not client.has_collection('quick_setup'):
    client.create_collection(collection_name='quick_setup', dimension=5, metric_types="IP")

data = [
    {"id": 0,
     "vector": [0.3580376395471989, -0.6023495712049978, 0.18414012509913835, -0.26286205330961354, 0.9029438446296592],
     "color": "pink_8682"},
    {"id": 1,
     "vector": [0.19886812562848388, 0.06023560599112088, 0.6976963061752597, 0.2614474506242501, 0.838729485096104],
     "color": "red_7025"},
    {"id": 2,
     "vector": [0.43742130801983836, -0.5597502546264526, 0.6457887650909682, 0.7894058910881185, 0.20785793220625592],
     "color": "orange_6781"},
]

client.delete(
    collection_name='quick_setup',
    filter="id in [0,1,2]"
)

res = client.insert(collection_name='quick_setup', data=data)

print(res)

client.create_partition(collection_name='quick_setup', partition_name='partitionA')

res = client.insert(
    collection_name='quick_setup',
    data=data,
    partition_name='partitionA'
)

print(res)
