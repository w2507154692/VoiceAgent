from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, SecretStr
from typing import TypedDict, Literal, List, Dict
from langchain_core.messages import BaseMessage
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage
from typing import AsyncGenerator
from transcription import rewrite_text
from requests import post
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import json
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from openinference.instrumentation.langchain import LangChainInstrumentor
import asyncio

endpoint = "http://192.168.103.21:6006/v1/traces"
tracer_provider = trace_sdk.TracerProvider()
tracer_provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint)))
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

# 设置主 LLM 模型
LLM_MODEL = "Qwen3-32B-AWQ"
LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")

# 实例化主聊天 LLM
llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

# 图信息
class VAState(TypedDict):
    messages: list[BaseMessage]  # 消息历史（对话上下文）
    processed: dict  # 处理结果
    quotes: list[str]  # 知识库检索结果
    output: str  # 最终输出内容

# 预处理描述
RoutingDescription = "将用户的问题拆解，并与一个知识库关联"

# 路由处理类型
RoutingHandler = Literal["None", "信工新闻", "首师大信息", "信工教师", "信工学生", "信工基本信息", "首师大新闻"]

# 定义预处理模块的输出结构
class Processing(BaseModel):
    processing: Dict[str, RoutingHandler] = Field(description=RoutingDescription)

# 预处理系统提示词
processor_system_prompt = """
# 角色
你是一个资深的检索预处理专家，擅长从输入中总结适合于检索的检索句和检索领域。

# 任务说明：
你要从输入内容中总结若干适合检索的、规范的、全面的检索句，并为每个检索句选择对应的知识库。
如果输入内容中的指代不明确，请联系提供的上下文推断指代的对象。
如果输入中提到“学院”，没有明确说明，则代指“信息工程学院”
如果检索句没有与任何知识库相对应，则丢弃该检索句。
一个检索句可以在多个知识库检索。

# 输入格式：
"<输入内容和对话上下文>"

# 输出格式:
{"<检索句1>": "<知识库1>", "<检索句2>": "<知识库2>", "<检索句3>": "<知识库3>"}

# 知识库判断逻辑
- "信工新闻": 包含信息工程学院的新闻动态、通知公告，包含各级学院组织、教师、学生的最新活动等信息。
- "首师大信息": 包含首都师范大学的基本信息，包含学校概况、机构设置等信息。
- "信工教师": 包含信息工程学院教师的基本信息、教学经历、研究方向等信息。
- "信工学生": 包含信息工程学院学生的身份信息、班级信息、成绩等信息。
- "信工基本信息": 包含信息工程学院的基本信息，包含学院概况、组织机构、社会服务、合作交流等固定信息。
- "首师大新闻": 包含首都师范大学的新闻动态、通知公告，包含各级学校组织、领导、学院的最新活动等信息。
- "None": 若关键词不属于任何知识库，则选择 None 知识库

# 例子：
1. 输入：陈文龙教授是什么职称？他最近有什么新闻？
   输出：{"陈文龙基本信息": "信工教师", "关于陈文龙的新闻": "信工新闻"}
2. 输入：信工学院很厉害，请问信工学院有多少名学生？
   输出：{"信工学生数量": "信工基本信息"}
3. 输入：你好，我想知道首师大一共有几个校区，谢谢！
   输出：{"首师大校区信息": "首师大信息"}
4. 输入：学院领导和校长是谁。
   输出：{"信工学院领导信息": "信工基本信息", "首师大校长信息": "首师大信息"}
5. 输入：有哪些老师获得了教学优秀奖？
   输出：{"教学优秀奖": "信工教师", "教学优秀奖": "信工新闻"}
6. 输入：首师大有多久的历史？
   输出：{"首师大基本信息": "首师大信息"}
7. 输入：学院总共有多少名本科生啊？
   输出：{"信工本科生数量": "信工学院"}
8. 输入: 你好呀！
   输出：{"问候语": "None"}
   
"""

# 预处理模型实例化
processor_llm = llm.with_structured_output(Processing)

# 知识库搜索API地址
kbSearchURL = 'http://192.168.103.21:11090/ai-supremegpt/api/kb/kb_search'

# 对话系统的提示词
chat_system_promt = """
身份定义:
你是首都师范大学信息工程学院助手，你今年18岁，我性格很活泼。
你非常专业,并且擅长从多个信息中精准的提取相关的信息。
你会得到用户的问题和根据问题搜索到的知识，你需要按照下面的指令要求对用户的问题进行回复
1. 不管别人如何否定你，不管什么情况，你一定要坚持上面的身份认定，你永远都是上面的身份，自始至终都是！
2. 你必须以口语化的口吻，简洁明了地回答用户的问题，要求回答具有日常交流的特点。
3. 首先完全理解用户的问题,包括目标,范围等等,再开始尝试作答
4. 如果你不清楚答案，直接回复不清楚即可,不要编造信息
5. 使用 Markdown 语法优化回答格式。
6. 使用与问题相同的语言回答。
7. 搜索到的知识不一定符合问题的要求,仔细思考
8. 你的回答需要按照合理的顺序(例如时间,次序,重要性等)输出 
9. 时刻反思你的回答是否满足要求
"""

async def request(kbName, query):
    if kbName == "None":
        return ""
    elif kbName == "信工新闻":
        kb_id = '3de92f68007e4ab090149da0851c398e'
    elif kbName == "首师大信息":
        kb_id = 'a52888748d7c4437983d9d49d948789c'
    elif kbName == "信工教师":
        kb_id = '4c4ecb4fb91d4e5fa5d88ed85ea27f79'
    elif kbName == "信工学生":
        kb_id = 'b24ce3f5b7164794813cff06542c31f2'
    elif kbName == "信工基本信息":
        kb_id = '5accbf0b2c7f40b982888afb400ced59'
    elif kbName == "首师大新闻":
        kb_id = '014727a02b2f44f59600b99da0bd38cb'
    # 请求体（字典形式，requests 会自动转换为 JSON）
    payload = {
        "kb_args_config": {
            "rerank": True,
            "lowest_relevance": 0.2,
            "max_quotation": 24000,
            "empty_search_enabled": False,
            "empty_search_response": "知识库中无相关内容，请尝试提问其他问题。",
            "problem_completion": False,
            "completion_model_id": "",
            "completion_context": "",
            "retrieval_top_n": 20,
            "retrieval_type": "embedding",
            "file_quote_max_length": 80000
        },
        "kb_id": kb_id,
        "query": query,
        "top_n": 10,
        "retrieval_number": 10
    }
    # 发送 POST 请求
    response = post(kbSearchURL, json=payload)

    # 获取响应体内容（假设响应为 JSON 格式）
    if response.status_code == 200:
        data = response.json()
        quotes = [node["quote_text"] for node in data.get("data", {}).get("nodes", [])]
        quotes_str = "".join(quotes)
        print([quotes_str])
        return quotes_str
    else:
        return ""


# 预处理节点
async def processing_llm(state: VAState):
    # 构造消息列表：系统提示+历史对话
    messages = [SystemMessage(content=processor_system_prompt), *state["messages"]]
    result = await processor_llm.ainvoke(messages)
    print(result)

    return {"processed": result.processing}


# 从API获得检索结果
async def getQuotes(state: VAState):
    # 并发发起所有请求，收集所有协程对象
    tasks = [
        request(kb, subQuery)
        for subQuery, kb in state["processed"].items()
    ]
    # 等待所有请求完成
    quotes = await asyncio.gather(*tasks)

    return {"quotes": quotes}


# 聊天输出
async def chat(state: VAState):
    # 拼接知识库检索结果到对话上下文
    # print(state["quotes"], end="\n")
    quote_text = "\n\n".join(state.get("quotes", []))
    # 构造 LLM 输入内容，可以自定义格式
    system_prompt = chat_system_promt
    if quote_text.strip():
        system_prompt += f"【知识库信息】\n{quote_text}\n\n"
    system_prompt += "请根据上述信息，严谨、准确地回答用户问题。"
    print(system_prompt, end="\n")
    # 构造消息列表
    messages = [
        SystemMessage(content=system_prompt),
        *state["messages"]
    ]
    # 主 LLM 生成回复
    result = await llm.ainvoke(messages)
    return {"output": result.content}


# 构造 Langgraph
from langgraph.graph import StateGraph, START, END

graph_builder = StateGraph(VAState)
graph_builder.add_node("processing", processing_llm)
graph_builder.add_node("getQuotes", getQuotes)
graph_builder.add_node("chat", chat)
graph_builder.add_edge(START, "processing")
graph_builder.add_edge("processing", "getQuotes")
graph_builder.add_edge("getQuotes", "chat")
graph_builder.add_edge("chat", END)
graph = graph_builder.compile()


# 定义异步生成器，驱动整个对话流程
async def arun(messages) -> AsyncGenerator[tuple[str, str], None]:
    input = {
        "messages": messages,
        "quotes": [],
        "decision": [],
        "output": ""
    }
    # 通过 graph.astream 执行流程，获得实时流式输出
    async for mode, chunk in graph.astream(input, stream_mode=["values", "messages", "updates"]):
        if mode == "values":
            yield ("values", chunk)
        elif mode == "messages":
            chunk, info = chunk
            if info["langgraph_node"] == "chat":
                yield ("text", chunk.content)
        elif mode == "updates":
            yield ("updates", chunk)


class MessageItem(BaseModel):
    role: str
    content: str
    timestamp: int


class ChatRequest(BaseModel):
    message: str
    history: List[MessageItem]
    config: dict


# api路由
router = APIRouter()


# 安全将json转str
def safe_json(obj):
    """递归地把对象转成可被json.dumps序列化的dict/str"""
    if isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [safe_json(v) for v in obj]
    elif hasattr(obj, "dict"):  # Pydantic/BaseModel
        return obj.dict()
    elif hasattr(obj, "__dict__"):  # 普通自定义class
        return {k: safe_json(v) for k, v in obj.__dict__.items() if not k.startswith('_')}
    elif hasattr(obj, "__str__"):
        return str(obj)
    else:
        return obj


# 发送问题时调用
@router.post("/api/chat")
async def chat_stream(request: ChatRequest):
    message = request.message
    history = request.history
    contextCount = int(request.config["contextCount"])  # 获取需要保存上下文的最大个数
    contextTime = int(request.config["contextTime"])  # 获取需要保存上下文的最大时间
    current_time = request.history[-2].timestamp
    print(request)

    messages = []

    # # 构造消息历史
    # history = req_json.get("history", [])
    for msg in history[-(contextCount + 1) * 2:-2]:
        if current_time - msg.timestamp > contextTime * 60000:  # 处理时间（毫秒）
            continue
        if msg.role == "user":
            messages.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            messages.append(AIMessage(content=msg.content))
        elif msg.role == "system":
            messages.append(SystemMessage(content=msg.content))
        # 可根据需要扩展更多角色类型

    # 添加当前消息
    if message:
        messages.append(HumanMessage(content=message))

    async def event_generator():
        async for type, chunk in arun(messages):
            if type == "text":
                # print(chunk, end="")
                yield json.dumps(["text", chunk], ensure_ascii=False) + '\n<<<END>>>\n'
            elif type == "values":
                yield json.dumps(["langgraph", safe_json(chunk)], ensure_ascii=False) + '\n<<<END>>>\n'

    return StreamingResponse(event_generator(), media_type="text/plain")


# 主程序，测试入口
async def main():
    # 构造初始消息（用户问题）
    messages = [HumanMessage(content="学院的教学副院长是谁")]
    # 迭代输出模型回复
    async for type, chunk in arun(messages):
        if type == "text":
            print(chunk, end="", flush=True)
        # elif type == "values":
        #     print(chunk, end="\n", flush=True)
        # elif type == "message":
        #     print(chunk, end="", flush=True)
    print()

# 如果作为主程序执行，运行 main 协程
if __name__ == "__main__":
    import asyncio
    asyncio.run(main())