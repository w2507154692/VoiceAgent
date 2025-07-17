from mem0 import MemoryClient
from langchain_openai import ChatOpenAI
from openai import OpenAI
from pydantic import BaseModel, Field, SecretStr
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage
import warnings

# 抑制特定警告（可选）
warnings.filterwarnings("ignore", category=DeprecationWarning,
                       message="output_format='v1.0' is deprecated")

# 设置主 LLM 模型名称
LLM_MODEL = "Qwen3-32B-AWQ"
# 设置主 LLM 的 API 地址
LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
# 设置主 LLM 的 API KEY，并用 SecretStr 保护
LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")

llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

memory = MemoryClient(api_key='m0-NAV1oFaXTxVvpFglRmtV5xWInVETMgPyi6QBM17k')


def chat_with_memories(message: str, user_id: str = "default_user") -> str:
    # Retrieve relevant memories
    relevant_memories = memory.search(query=message, user_id=user_id, limit=3)
    print(relevant_memories)
    memories_str = "\n".join(f"- {entry['memory']}" for entry in relevant_memories)

    # Generate Assistant response
    system_prompt = f"你是一个有用的人工智能。根据查询和记忆回答问题。\n用户记忆:\n{memories_str}"
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": message}]
    llm_messages = [SystemMessage(content=system_prompt), HumanMessage(content=message)]
    response = llm.invoke(llm_messages)
    assistant_response = response.content

    # Create new memories from the conversation
    messages.append({"role": "assistant", "content": assistant_response})
    memory.add(messages, user_id=user_id)

    return assistant_response

def main():
    print("Chat with AI (type 'exit' to quit)")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == 'exit':    #输入exit退出
            print("Goodbye!")
            break
        print(f"AI: {chat_with_memories(user_input)}")

if __name__ == "__main__":
    main()