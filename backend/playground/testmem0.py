import chromadb

# 初始化 Chroma 客户端
client = chromadb.PersistentClient(path="/path/to/save/to")

# 创建集合
collection = client.create_collection(name="news_articles", embedding_function=emb_fn)