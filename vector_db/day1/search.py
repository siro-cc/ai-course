from pymilvus import MilvusClient

client = MilvusClient(uri='http://38.76.197.154:19530', db_name='my_database')

client.use_database('my_database')

query_vector = [0.35803765058517456, -0.602349579334259, 0.1841401308774948, -0.26286205649375916, 0.9029438495635986]

res = client.search(
    collection_name="quick_setup",
    data=[query_vector],
    limit=5,
    search_params={"metric_type": "COSINE"}
)

print("1", res)

query_vector_2 = [0.6060702800750732,-0.37650805711746216,-0.7710759043693542,0.3699388802051544,0.5507513284683228]

res = client.search(
    collection_name="quick_setup",
    data=[query_vector,query_vector_2],
    limit=5,
    search_params={"metric_type": "COSINE"},
    partition_names=["partitionA"]
)
print("2",res)

# 指定输出字段
res = client.search(
    collection_name="quick_setup",
    data=[query_vector],
    limit=5,
    output_fields=["id","color"] #color这里为动态字段
)

print("3",res)

# 增加过滤条件，比如按color过滤
res = client.search(
    collection_name="quick_setup",
    data=[query_vector],
    limit=5,
    output_fields=["id","color"], #color这里为动态字段
    filter='color like "%2049%"' # 按动态字段color过滤，内容包括2049
)

print("5",res)

# 范围搜索
search_params = {
    "metric_type": "COSINE",
    "params": {
        "radius": 0.8, #搜索空间的外边界。它指定了一个距离值，只有那些与查询向量之间的距离小于或等于这个值的向量才会被考虑作为潜在的匹配项
        "range_filter": 1.0 #通过设置 range_filter，你可以定义一个内边界（最小距离）和外边界（最大距离，即 radius），从而创建一个距离范围。只有当向量与查询向量的距离同时满足不小于内边界且不大于外边界时，该向量才会被认为是匹配的。
    }
}