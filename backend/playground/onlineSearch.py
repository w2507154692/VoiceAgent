import json
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, SecretStr
from typing import TypedDict, Literal, List
from langchain_core.messages import BaseMessage
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage, FunctionMessage
from typing import AsyncGenerator
from typing import Literal
from duckduckgo_search import DDGS

# 设置主模型
LLM_MODEL = "Qwen3-32B-AWQ"
LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")
llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

# 定义图信息格式
class VAState(TypedDict):
    messages: list[BaseMessage]   # 消息历史（对话上下文）
    keywords: list[str]     # 搜索关键词
    searchResults: list[ToolMessage]    # 搜索结果
    output: str                   # 最终输出内容

# 关键词描述
ProcessDescription = "提取一个或多个关键词"

# 定义关键词结构
class ProcessResponse(BaseModel):
    keywords: List[str] = Field(description=ProcessDescription)

# 关键词模型提示词
process_system_promt = """
你是一个关键词提取器，你的任务是从用户的问题中提取若干个用于联网搜索的关键词
例如：
1.用户的问题：如何在Windows 10上安装Python并配置环境变量？你的回答：["windows10", "安装python", "配置环境变量"]
2.用户的问题：2025年中国新能源车市场有哪些值得关注的技术趋势和头部企业？你的回答：["2025", "中国", "新能源汽车", "市场", "技术趋势", "头部企业"]
"""

# 关键词模型强制输出为关键词格式
processLLM = llm.with_structured_output(ProcessResponse)

# 关键词提取节点
async def process_llm(state: VAState):
    # 构造消息列表：系统提示+历史对话
    messages = [SystemMessage(content=process_system_promt), *state["messages"]]
    # 让路由 LLM 作出决策
    result = await processLLM.ainvoke(messages)
    # 返回决策结果
    return {"keywords": result.keywords}

# 搜索节点
async def onlineSearch(state: VAState):
    print(state["keywords"])
    search_term = " ".join(state["keywords"])
    with DDGS() as ddgs:
        results = list(ddgs.text(keywords=search_term, region="cn-zh", safesearch="off", max_results=5))
    print(results)
    return {"searchResults": json.dumps(results, ensure_ascii=False)}

# 聊天提示词
chat_system_promt = """
你是一个聊天助手，你会收到用户的提问以及联网搜索结果。
你的任务是根据联网搜索结果回答用户的问题。
永远记住，不要质疑或者纂改联网搜索结果，请坚信联网搜索结果的正确性！
"""

# 聊天节点
async def chat(state: VAState):
    messages = [SystemMessage(chat_system_promt), *state["messages"]]
    for searchResult in state["searchResults"]:
        messages.append(searchResult)
    result = await llm.ainvoke(messages)

    return {"output": result}


# LangGraph建图
from langgraph.graph import StateGraph, START, END
graph_builder = StateGraph(VAState)
graph_builder.add_node("process", process_llm)
graph_builder.add_node("onlineSearch", onlineSearch)
graph_builder.add_node("chat", chat)
graph_builder.add_edge(START, "process")
graph_builder.add_edge("process", "onlineSearch")
graph_builder.add_edge("onlineSearch", "chat")
graph_builder.add_edge("chat", END)
graph = graph_builder.compile()

# 定义异步生成器，驱动整个对话流程
async def arun(messages) -> AsyncGenerator[tuple[str, str], None]:
    input = {"messages": messages}
    # 通过 graph.astream 执行流程，获得实时流式输出
    async for mode, chunk in graph.astream(input, stream_mode=["updates", "messages"]):
        # 如果是消息流，且到达 chat 节点，输出文本内容
        if mode == "messages":
            chunk, info = chunk
            if info["langgraph_node"] == "chat":
                yield ("text", chunk.content)
        # 如果是状态更新流，且有 chat 输出，输出消息内容
        elif mode == "updates":
            if "chat" in chunk:
                yield ("message", chunk["chat"]["output"])

# 主程序，测试入口
async def main():
    # 构造初始消息（用户问题）
    messages = [HumanMessage(content="最近若塔怎么了？")]
    # 迭代输出模型回复
    async for type, chunk in arun(messages):
        if type == "text":
            print(chunk, end="", flush=True)
    print()

# 如果作为主程序执行，运行 main 协程
if __name__ == "__main__":
    import asyncio
    asyncio.run(main())