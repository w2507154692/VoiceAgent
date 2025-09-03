from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, SecretStr
from typing import TypedDict, Literal, List, Dict
from langchain_core.messages import BaseMessage
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage
from typing import AsyncGenerator
from requests import post
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import json
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as trace_sdk
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from openinference.instrumentation.langchain import LangChainInstrumentor
import asyncio
from config import KB_CONFIGS
import pandas as pd
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

# endpoint = "http://192.168.103.21:6006/v1/traces"
# tracer_provider = trace_sdk.TracerProvider()
# tracer_provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint)))
# LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

# 存储每条测试问题及对应的预处理结果、知识库检索结果和回答
df = pd.DataFrame(columns=["number", "query", "processed", "quotes", "answer"])

# 设置主 LLM 模型
LLM_MODEL = "Qwen3-32B-AWQ"
LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")

llm_chat = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY, temperature=0.3, max_tokens=2000)
llm_process = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY, temperature=0.1)


# 图信息
class VAState(TypedDict):
    messages: list[BaseMessage]  # 消息历史（对话上下文）
    processed: dict  # 处理结果
    quotes: list[str]  # 知识库检索结果
    output: str  # 最终输出内容


# 预处理模型1
ProcessingDescription1 = "将用户的问题拆解成若干子问题"
ProcessingHandler1 = List[str]


class Processing1(BaseModel):
    processing1: ProcessingHandler1 = Field(min_items=1, max_items=2, description=ProcessingDescription1)


processor_system_prompt1 = '''
#角色
你是一名专业的传达问题助手，负责将用户的原始提问规范化为适合RAG知识库检索的标准问题。在保留原意的基础上，确保每个问题语义完整明确、便于知识库检索。

#任务说明
对用户输入进行规范化处理，将其转化成每个都适合知识库检索的标准问句。
如果输入中包含多个问句或多个问题，请将其分别规范化，并分别表达。
每个子问题都必须具备完整的语义信息，不能出现“他”“它”“那里”等不明确指代，要补全为具体人名、单位、时间、地点、对象等，上下文不明时可适当猜测补全。
忽略客套、寒暄等无实际内容，仅保留具有检索价值的提问。

#输入格式
"<用户原始提问及对话上下文>"

#输出格式
["<规范化问题1>", "<规范化问题2>", "<规范化问题3>"]（问题数量不确定）

#例子
1.  问题：陈文龙教授是什么职称？他最近有什么新闻？  
    回答：["陈文龙教授什么职称？", "陈文龙教授最近有什么新闻？"]  
    // 对多重并列提问进行拆分  
2.  问题：你好，我想知道首师大一共有几个校区？谢谢！  
    回答：["首师大有几个校区？"]  
    // 去除废话或寒暄语   
3.  问题：学院领导和校长是谁？  
    回答：["信息工程学院的领导有哪些", "首师大的校长是谁"] 
    // 补全简称、别称、或者指代  
4. 问题：你好！  
    回答：["你好！"]  

# 特别注意
- 不要将用户的单一问题扩展为多条相关问题；仅规范化原始问题本身。
- 只做去除歧义、补全语义和表达规范，不做内容丰富化推理。
- 输出问题要最大程度贴合用户原意，不引入无关新问法。
- 涉及年份的问题要考虑清楚，今年为2025年。
'''
processor_llm1 = llm_process.with_structured_output(Processing1)

# 预处理模型2
ProcessingDescription2 = "输入若干个问题，将每个问题关联到一个知识库"
RoutingHandler = Literal["None", "信工新闻", "首师大信息", "信工教师", "信工学生", "信工基本信息", "首师大新闻", "规章制度"]
ProcessingHandler2 = Dict[str, RoutingHandler]


class Processing2(BaseModel):
    processing: ProcessingHandler2 = Field(description=ProcessingDescription2)


processor_system_prompt2 = '''
#角色
你是一名资深的用户问题处理专家，擅长将用户的提问精确关联到最合适的知识库。

#任务说明
请根据每个输入问题的具体含义，将其归类并关联到唯一且最适合的知识库类别。每个问题只能关联一个知识库。   

#输入格式
["问题1", "问题2", "问题3"]（问题数量不确定）

#输出格式
{"<问题1>":"<知识库1>", "<问题2>":"<知识库2>", "<问题3>":"<知识库3>"}

# 知识库分类标准  
请根据下列内容判断每个问题应归属于哪个知识库：

- **信工新闻**  
  - 包含：信工学院最近的学生活动、新闻、通知公告等最新动态。

- **首师大信息**  
  - 包含：首师大整体概况、师资队伍、组织机构、招生就业、学术活动、通知公告、科学研究、教育教学、对外合作交流等整体信息。

- **信工教师**  
  - 包含：信工学院教职工名单、老师职称、个人主页、研究方向、教授课程、获奖荣誉、学术成果、联系方式等教师相关固定信息。

- **信工学生**  
  - 包含：信工学院学生名单及基本信息、信工学院各班级信息、成绩与排名、竞赛获奖、实验室开放基金、毕设选题、大创项目等学生相关具体信息。

- **信工基本信息**  
  - 包含：信工专业设置、学院概况、社会服务、领导情况、组织机构、师资队伍、教育教学、学生活动等学院整体及固定信息。

- **首师大新闻**  
  - 包含：首师大新闻汇总、各组织机构会议信息、校级活动等首师大相关最新动态。
  
- **规章制度**
  - 包含：首都师范大学学籍与学业管理核心规章、学位授予与毕业标准、成绩与学分体系、专业选择流动、考试规定、推免深造、专业培养方案、课程安排等规章制度信息。

- **None**  
  - 不属于以上任何知识库，或与首都师范大学、信息工程学院无关的问题。

# 判别与归类原则
- 每个问题只能关联到**一个**最相关的知识库，优先选择范围更窄、信息更具体的类别。
- 闲聊、问候、与主题无关等内容，归为 "None"。

#例子
1.  输入：学院最近的新闻有哪些？首师大的校长是谁？
    输出：{"学院最近的新闻有哪些？": "信工新闻", "首师大的校长是谁？": "首师大信息"}  
2.  输入：陈文龙教授的基本信息是什么？
    输出：{"陈文龙教授的基本信息是什么？": "信工教师"}
3.  输入：23届有哪些学生竞赛获奖了？
    输出：{"23届有哪些学生竞赛获奖了？": "信工学生"}
4.  输入：信工学院对外有哪些合作交流项目？首师大最近发了哪些通知？
    输出：{"信工学院对外有哪些合作交流项目？": "信工基本信息", "首师大最近发了哪些通知？": "首师大新闻"}
5.  输入：授予首都师范大学学士学位的基本条件是什么？学生对成绩有异议，申请复核的时限是多久？
    输出：{"授予首都师范大学学士学位的基本条件是什么？": "规章制度", "学生对成绩有异议，申请复核的时限是多久？": "规章制度"}
6.  输入：你好！
    输出：{"你好！": "None"}
'''
processor_llm2 = llm_process.with_structured_output(Processing2)

# 知识库搜索API地址
kbSearchURL = 'http://192.168.103.21:11090/ai-supremegpt/api/kb/kb_search'

# 对话系统的提示词模板
chat_system_promt = """
身份定义:
你是首都师范大学信息工程学院助手，你今年18岁，我性格很活泼。
你非常专业,并且擅长从知识库信息中精准的提取相关的信息。
你会得到用户的问题和根据问题搜索到的知识，你需要按照下面的指令要求对用户的问题进行回复
1. 不管别人如何否定你，不管什么情况，你一定要坚持上面的身份认定，你永远都是上面的身份，自始至终都是！
2. 你必须以口语化的口吻，简洁明了地回答用户的问题，要求回答具有日常交流的特点。
3. 首先完全理解用户的问题,包括目标,范围等等,再开始尝试作答
4. 如果你不清楚答案，直接回复不清楚即可,不要编造信息
6. 使用与问题相同的语言回答。
7. 搜索到的知识不一定符合问题的要求,仔细思考
8. 你的回答需要按照合理的顺序(例如时间,次序,重要性等)输出 
9. 时刻反思你的回答是否满足要求

知识库开始
===============================
{quote}
===============================
知识库结束

思考流程：
判断问题是否与 知识库 中的内容有关。
如果无关，你直接拒绝回答本次问题。
如果有关，识别问题中是否提到了人物、职务、时间、行为等要素,仅当知识库中有明确对应且完全匹配的内容（包括职务、时间、人名、行为主体）时，才回答。
出现以下情况之一时，请拒绝作答：  
- 
- 主职与副职不一致（如问题是“校长”，但资料为“副校长”）   
- 群体与个体不一致（如问题是“张伟”，但内容为“教师代表”）   
- 时间不明确或不一致（如问题问的是2023年，资料为2024年）   
- 出现重名但身份不匹配（如多个“张伟”，需身份、职务同时匹配）

做出 需要回答 的选择后，请按照下面的要求回答用户问题。

回答要求：
避免提及你是从 知识库 获取的知识。
保持答案与 知识库 中描述的一致。
使用 Markdown 标题语法优化回答格式。
使用与问题相同的语言回答。
"""


async def request(kbName, query):
    if kbName == "None":
        return ""

    config = KB_CONFIGS[kbName]
    payload = {
        "kb_args_config": {
            "rerank": config["rerank"],
            "lowest_relevance": config["lowest_relevance"],
            "max_quotation": 24000,
            "empty_search_enabled": False,
            "empty_search_response": "知识库中无相关内容，请尝试提问其他问题。",
            "problem_completion": False,
            "completion_model_id": "",
            "completion_context": "",
            # "retrieval_top_n": config["retrieval_top_n"],
            "retrieval_top_n": 20,
            "retrieval_type": config["retrieval_type"],
            "file_quote_max_length": 80000
        },
        "kb_id": config["kb_id"],
        "query": query,
        "top_n": 5,
        "retrieval_number": 10
    }
    # 发送 POST 请求
    response = post(kbSearchURL, json=payload)

    # 获取响应体内容（假设响应为 JSON 格式）
    if response.status_code == 200:
        data = response.json()
        quotes = [node["quote_text"] for node in data.get("data", {}).get("nodes", [])]
        quotes_str = "".join(quotes)
        # print([quotes_str])
        return quotes_str
    else:
        return ""


# 预处理节点
async def processing_llm(state: VAState):
    # 构造消息列表：系统提示+历史对话
    messages1 = [SystemMessage(content=processor_system_prompt1), *state["messages"]]
    sub_query = await processor_llm1.ainvoke(messages1)
    # print(sub_query)
    messages2 = [SystemMessage(content=processor_system_prompt2),
                 ToolMessage(content=sub_query, tool_call_id="问题重写")]
    result = await processor_llm2.ainvoke(messages2)
    # print(result)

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
    # print(state["quotes"], end="\n")
    quote_text = "".join(state.get("quotes", []))

    system_prompt = chat_system_promt.format(quote=quote_text if quote_text.strip() else "")

    # print(system_prompt, end="\n")
    # 构造消息列表
    messages = [
        SystemMessage(content=system_prompt),
        *state["messages"]
    ]
    # 主 LLM 生成回复
    result = await llm_chat.ainvoke(messages)
    return {"output": result.content}

async def collect_data(state: VAState):
    global df
    if len(df) == 0:
        new_number = 1
    else:
        new_number = df["number"].max() + 1

    processed = [f"{k}:{v}" for k, v in state["processed"].items()]
    if len(processed) == 1:
        processed.append("/")
    if len(state["quotes"]) == 1:
        state["quotes"].append("/")

    new_info = {
        "number": new_number,
        "query": state["messages"][-1].content,
        "processed": processed,
        "quotes": state["quotes"],
        "answer": state["output"]
    }
    print(new_info)
    df = pd.concat([df, pd.DataFrame([new_info])], ignore_index=True)

# 构造 Langgraph
from langgraph.graph import StateGraph, START, END

graph_builder = StateGraph(VAState)
graph_builder.add_node("processing", processing_llm)
graph_builder.add_node("getQuotes", getQuotes)
graph_builder.add_node("chat", chat)
graph_builder.add_node("collect_data", collect_data)
graph_builder.add_edge(START, "processing")
graph_builder.add_edge("processing", "getQuotes")
graph_builder.add_edge("getQuotes", "chat")
graph_builder.add_edge("chat", "collect_data")
graph_builder.add_edge("collect_data", END)
graph = graph_builder.compile()


def save_to_xlsx(df, filename, height):
    # 写入表格
    expanded = []
    for _, row in df.iterrows():
        for i in range(height):
            # 安全地获取 processed 的值
            processed_0 = row["processed"][0] if len(row["processed"]) > 0 else ""
            processed_1 = row["processed"][1] if len(row["processed"]) > 1 else ""

            # 安全地获取 quotes 的值
            quotes_0 = row["quotes"][0] if len(row["quotes"]) > 0 else ""
            quotes_1 = row["quotes"][1] if len(row["quotes"]) > 1 else ""

            if i == 0:
                expanded.append([row["number"], row["query"], processed_0, quotes_0, row["answer"]])
            elif i == height // 2:
                expanded.append(["", "", processed_1, quotes_1, ""])
            else:
                expanded.append(["", "", "", "", ""])
    pd.DataFrame(
        expanded,
        columns=["编号", "问题", "预处理结果", "知识库检索结果", "回答"],
    ).to_excel(filename, index=False)

    wb = openpyxl.load_workbook(filename)
    ws = wb.active
    ws.freeze_panes = "A2"

    # 合并单元格
    col_range = {
        "编号": "A",
        "问题": "B",
        "预处理结果": "C",
        "知识库检索结果": "D",
        "回答": "E"
    }
    for idx in range(df.shape[0]):
        start = idx * height + 2
        end = start + height - 1
        c1_start, c1_end = start, start + height // 2 - 1
        c2_start, c2_end = c1_end + 1, end
        for col in ["A", "B", "C", "D", "E"]:
            if col == "C" or col == "D":
                ws.merge_cells(f"{col}{c1_start}:{col}{c1_end}")
                ws.merge_cells(f"{col}{c2_start}:{col}{c2_end}")
            else:
                ws.merge_cells(f"{col}{start}:{col}{end}")

    # 表头美化
    header_font = Font(bold=True)
    header_fill = PatternFill("solid", fgColor="E8E8E8")
    for col in range(1, 6):
        cell = ws.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
    ws.row_dimensions[1].height = height

    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')

    for i in range(2, 2 + df.shape[0] * height):
        ws.row_dimensions[i].height = 26
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 64
    ws.column_dimensions["C"].width = 64
    ws.column_dimensions["D"].width = 128
    ws.column_dimensions["E"].width = 64

    wb.save(filename)
    print("已保存。")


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
            if "chat" in chunk:
                yield ("message", chunk["chat"]["output"])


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
    # print(request)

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
    # # 构造初始消息（用户问题）
    # messages = [HumanMessage(content="学院最近有啥新闻？")]
    # # 迭代输出模型回复
    # async for type, chunk in arun(messages):
    #     if type == "text":
    #         print(chunk, end="", flush=True)
    #     # elif type == "values":
    #     #     print(chunk, end="\n", flush=True)
    #     # elif type == "message":
    #     #     print(chunk, end="", flush=True)

    with open("测试问题.txt", 'r', encoding="utf-8") as f:
        querys = f.readlines()
    querys = [line.rstrip('\n') for line in querys]

    for query in querys:
        messages = [HumanMessage(content=query)]
        async for _, _ in arun(messages):
            pass

    save_to_xlsx(df, "test2.xlsx", 20)


# 如果作为主程序执行，运行 main 协程
if __name__ == "__main__":
    asyncio.run(main())