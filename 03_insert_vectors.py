from pprint import pprint

from pymilvus import MilvusClient


MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "vector_demo"


client = MilvusClient(uri=MILVUS_URI)


vectors = [
    {
        "id": 1,
        "vector": [1.0, 0.0],
        "label": "向右",
    },
    {
        "id": 2,
        "vector": [0.0, 1.0],
        "label": "向上",
    },
    {
        "id": 3,
        "vector": [-1.0, 0.0],
        "label": "向左",
    },
    {
        "id": 4,
        "vector": [0.7, 0.7],
        "label": "右上",
    },
]


result = client.insert(
    collection_name=COLLECTION_NAME,
    data=vectors,
)

print("插入结果：")
pprint(result)