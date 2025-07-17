# 测试文件-无实际作用

import os
from mem0 import Memory
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr
from pymongo import MongoClient

# Set necessary environment variables for your chosen LangChain provider
# os.environ["OPENAI_API_KEY"] = "sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6"
#
LLM_MODEL = "Qwen3-32B-AWQ"
LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")
#
# # Initialize a LangChain model directly
llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

embeddings = OpenAIEmbeddings(model="bge-m3", base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

config = {
    "llm": {
        "provider": "langchain",
        "config": {
            "model": llm
        }
    },
    "embedder": {
        "provider": "langchain",
        "config": {
            "model": embeddings
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "voiceagent",
            "host": "localhost",
            "embedding_model_dims": 1024,
            "port": 6333,
        }
    }
}

m = Memory.from_config(config)
messages = [
    {"role": "user", "content": "I'm planning to watch a movie tonight. Any recommendations?"},
    {"role": "assistant", "content": "How about a thriller movies? They can be quite engaging."},
    {"role": "user", "content": "I'm not a big fan of thriller movies but I love sci-fi movies."},
    {"role": "assistant", "content": "Got it! I'll avoid thriller recommendations and suggest sci-fi movies in the future."}
]
m.add(messages, user_id="alice", metadata={"category": "movies"},infer=False)