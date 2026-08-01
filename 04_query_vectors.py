from pprint import pprint

from pymilvus import MilvusClient


MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "vector_demo"


client = MilvusClient(uri=MILVUS_URI)


records = client.query(
    collection_name=COLLECTION_NAME,
    filter="id >= 1",
    output_fields=["id", "vector", "label"],
    limit=10,
)

print("当前 collection 中的数据：")
pprint(records)