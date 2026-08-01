from pprint import pprint

from pymilvus import MilvusClient


MILVUS_URI = "http://127.0.0.1:19530"
COLLECTION_NAME = "vector_demo"


client = MilvusClient(uri=MILVUS_URI)


query_vector = [0.9, 0.1]


results = client.search(
    collection_name=COLLECTION_NAME,
    data=[query_vector],
    anns_field="vector",
    limit=4,
    search_params={
        "metric_type": "COSINE",
    },
    output_fields=["id", "label", "vector"],
)


print("原始搜索结果：")
pprint(results)


print("\n整理后的排名：")

for rank, hit in enumerate(results[0], start=1):
    entity = hit["entity"]

    print(
        f"第 {rank} 名："
        f"id={entity['id']}，"
        f"label={entity['label']}，"
        f"vector={entity['vector']}，"
        f"score={hit['distance']:.6f}"
    )
