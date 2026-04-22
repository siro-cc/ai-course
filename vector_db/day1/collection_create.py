from pymilvus import MilvusClient, FieldSchema, DataType, CollectionSchema

client = MilvusClient(uri='http://38.76.197.154:19530', db_name='my_database')

id_field = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, description="primary id")
age_field = FieldSchema(name="age", dtype=DataType.INT64, description="age")
embedding_field = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128, description="embedding")

position_field = FieldSchema(name="position", dtype=DataType.VARCHAR, max_length=256, is_partition_key=True,
                             description="position")

schema = CollectionSchema(fields=[id_field, age_field, position_field, embedding_field], auto_id=False,
                          enable_dynamic_field=True, description="desc of a collection")

collection_name = "schema_collection1"

collection = client.create_collection(collection_name=collection_name, schema=schema, dimension=768)
