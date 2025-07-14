# 测试文件-无实际作用

import os
from mem0 import Memory
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

# Set necessary environment variables for your chosen LangChain provider
# os.environ["OPENAI_API_KEY"] = "sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6"
#
# LLM_MODEL = "Qwen3-32B-AWQ"
# LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
# LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")
#
# # Initialize a LangChain model directly
# llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

# Pass the initialized model to the config
os.environ["OPENAI_API_KEY"] = "sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6"  # used for embedding model

openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small")

config = {
    "llm": {
        "provider": "vllm",
        "config": {
            "model": "Qwen3-32B-AWQ",
            "vllm_base_url": "http://192.168.103.21:31091/spiritx-api/v1",
            "api_key": "sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6",
            "temperature": 0.1,
            "max_tokens": 2000,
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
m.add(messages, user_id="alice", metadata={"category": "movies"})