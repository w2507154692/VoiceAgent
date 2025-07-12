import os
from mem0 import Memory

# Set environment variables
os.environ["OPENAI_API_KEY"] = "sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6"
os.environ["OPENAI_BASE_URL"] = "http://192.168.103.21:31091/spiritx-api/v1"

config = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": "Qwen3-32B-AWQ",
            "temperature": 0.2,
            "max_tokens": 2000,
        }
    },
    "history_db_path": "history.db"
}

m = Memory.from_config(config)

# m = Memory()

messages = [
    {
        "role": "user",
        "content": "I like to drink coffee in the morning and go for a walk"
    }
]
result = m.add(messages, user_id="alice")