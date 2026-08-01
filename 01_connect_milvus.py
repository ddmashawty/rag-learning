from pymilvus import MilvusClient

milvus_uri = "http://127.0.0.1:19530"

client = MilvusClient(uri=milvus_uri)

collections = client.list_collections()

print("Milvus连接成功")
print("当前collections：",collections)
