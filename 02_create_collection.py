from pprint import pprint

from pymilvus import DataType, MilvusClient

MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "vector_demo"

#1.连接Milvus
client = MilvusClient(uri=MILVUS_URI)

#2.定义collection的数据结构
schema = MilvusClient.create_schema(
    auto_id=False,
    enable_dynamic_field=True
)

schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=2)
schema.add_field("label", DataType.VARCHAR, max_length=100)

#3.定义向量索引
index_params = client.prepare_index_params()

index_params.add_index(
    field_name="vector", 
    index_type="AUTOINDEX", 
    metric_type="COSINE",
)

# 4. 避免重复创建
existing_collections = client.list_collections()

if COLLECTION_NAME in existing_collections:
    print(f"Collection 已存在，不重复创建：{COLLECTION_NAME}")
else:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )
    print(f"Collection 创建成功：{COLLECTION_NAME}")


# 5. 查看 collection 信息
collection_info = client.describe_collection(
    collection_name=COLLECTION_NAME
)

load_state = client.get_load_state(
    collection_name=COLLECTION_NAME
)

print("\n当前所有 collections：")
print(client.list_collections())

print("\nvector_demo 的字段：")
pprint(collection_info["fields"])

print("\n加载状态：")
pprint(load_state)