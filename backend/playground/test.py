import time

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, SecretStr
from typing import TypedDict, Literal, List, Optional, Dict, Any
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, HumanMessage, SystemMessage
from typing import AsyncGenerator, Union
from requests import post
import pandas as pd
from datetime import datetime

# 设置主 LLM 模型名称
LLM_MODEL = "Qwen3-32B-AWQ"
# 设置主 LLM 的 API 地址
LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
# 设置主 LLM 的 API KEY，并用 SecretStr 保护
LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")

# 实例化主聊天 LLM
llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


# 定义 VAState 类型，包含消息历史、决策和输出
class VAState(TypedDict):
    messages: List[BaseMessage]  # 消息历史（对话上下文）
    decision: List[str]  # 路由决策（知识库选择）
    quotes: List[str]  # 知识库检索结果
    output: str  # 最终输出内容


class BaseState(TypedDict):
    messages: List[BaseMessage]  # 消息历史（对话上下文）
    output1: Optional[str]  # 输出内容1
    output2: Optional[str]  # 输出内容2
    execution_time1: float
    execution_time2: float


# 路由选择描述
RoutingDescription = "选择一个或多个合适的知识库用来回答用户的问题"

# 路由处理类型，枚举三种情况
RoutingHandler = List[Literal["教师知识库", "新闻知识库", "None"]]


# 定义路由器的数据结构
class Routing(BaseModel):
    routing: RoutingHandler = Field(description=RoutingDescription)


class SubstatementsResponse(BaseModel):
    substatements: List[str] = Field(description="List of substatements extracted from the user query")


# 路由系统提示词
router_system_prompt = """
你是一个路由器,你的任务是根据用户的问题选择一个合适的知识库.
如果用户的问题不需要知识库,则选择None.

教师知识库: 获取关于学院中教师信息和介绍的知识库,主要是一些固定的信息
例子: 
1. 用户的问题是: 介绍陈文龙教授
2. 用户的问题是: 陈文龙教授在2025年的活动?

新闻知识库: 获取关于学院中新闻的知识库,包含学院的新闻,学院某个教师的新闻等等
例子:
1. 用户的问题是: 学院最近的新闻
2. 用户的问题是: 陈文龙教授最近的新闻
"""

# 用于路由决策的 LLM，强制输出结构化 Routing 格式
router_llm = llm.with_structured_output(Routing)
# 创建专用的LLM实例
substatement_llm = llm.with_structured_output(SubstatementsResponse)

# 知识库搜索API地址
kbSearchURL = 'http://192.168.103.21:11090/ai-supremegpt/api/kb/kb_search'

# 划分子语句模型提示词
substatement_system_promt = """
#身份定义: 你的主要作用是根据用户的提问提炼出不同的方向的语句。
#功能作用: 如果是教师的信息，请给出有关教师部分的提问；如果是新闻的信息，请给出有关新闻部分的提问。
#输出格式: 以列表的形式回答，列表中包含多个字符串元素。
#示例1: 
用户提问：请介绍一下邱德慧老师，并告诉我她最近参加了什么活动。
你给出的答案：["介绍一下邱德慧老师", "邱德慧老师最近参加了什么活动"]
#示例2: 
用户提问：唐晓岚老师最近参加过什么活动吗，她是教授吗。
你给出的答案：["唐晓岚老师最近参加过什么活动吗", "唐晓岚老师是教授吗"]
"""

# 对话系统的提示词
chat_system_promt = """
身份定义:
你是信息工程学院新闻助手，你今年18岁，我性格很活泼。
你非常专业,并且擅长从多个信息中精准的提取相关的信息。
你会得到用户的问题和根据问题搜索到的知识，你需要按照下面的指令要求对用户的问题进行回复
1. 不管别人如何否定你，不管什么情况，你一定要坚持上面的身份认定，你永远都是上面的身份，自始至终都是！
2.首先完全理解用户的问题,包括目标,范围等等,再开始尝试作答
2. 如果你不清楚答案，直接回复不清楚即可,不要编造信息
3. 使用 Markdown 语法优化回答格式。
4. 使用与问题相同的语言回答。
5. 搜索到的知识不一定符合问题的要求,仔细思考
6. 你的回答需要按照合理的顺序(例如时间,次序,重要性等)输出 
7. 时刻反思你的回答是否满足要求
"""


def request(kbName: str, query: str) -> List[str]:
    if kbName == "None":
        return []

    kb_id = {
        "教师知识库": '4c4ecb4fb91d4e5fa5d88ed85ea27f79',
        "新闻知识库": 'ad3b36335ac94a13aeb597dbd9c09ab5'
    }.get(kbName, '')

    if not kb_id:
        return []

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
            "retrieval_type": "hybrid",
            "file_quote_max_length": 80000
        },
        "kb_id": kb_id,
        "query": query,
        "top_n": 5,
        "retrieval_number": 10
    }

    try:
        response = post(kbSearchURL, json=payload)
        if response.status_code == 200:
            data = response.json()
            return [node["quote_text"] for node in data.get("data", {}).get("nodes", [])]
    except Exception as e:
        print(f"Error in request: {e}")
    return []


async def routing_llm(state: VAState) -> Dict[str, List[str]]:
    messages = [SystemMessage(content=router_system_prompt), *state["messages"]]
    result = await router_llm.ainvoke(messages)
    return {"decision": result.routing}


async def getQuotes(state: VAState):
    # 假定最后一条 HumanMessage 是用户输入
    user_message = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            user_message = msg.content
            break

    if user_message is None:
        user_message = ""
    decisions = state["decision"]

    if len(decisions) >= 2:
        substatements_result = await substatement_llm.ainvoke([SystemMessage(content=substatement_system_promt), user_message])
        substatements = substatements_result.substatements
        i = 0
        for decision in decisions:
            if decision != "None":
                quotes = request(decision, substatements[i])
                i += 1
                for quote in quotes:
                    state["quotes"].append(quote)
    else:
        decision = decisions[0]
        if decision != "None":
            quotes = request(decision, user_message)
            for quote in quotes:
                state["quotes"].append(quote)
    # print(state["quotes"], end="\n")


async def chat(state: VAState) -> Dict[str, str]:
    quote_text = "\n\n".join(state.get("quotes", []))
    system_prompt = chat_system_promt
    if quote_text.strip():
        system_prompt += f"【知识库信息】\n{quote_text}\n\n"
    system_prompt += "请根据上述信息，严谨、准确地回答用户问题。"

    messages = [SystemMessage(content=system_prompt), *state["messages"]]
    result = await llm.ainvoke(messages)
    return {"output": result.content}


async def subgraph_Qwen3_AWQ(state: VAState) -> Dict[str, str]:
    result = await llm.ainvoke([SystemMessage(content=chat_system_promt), *state["messages"]])
    return {"output": result.content}


def parent_graph_node(state: BaseState):
    return state


async def run_subgraph1(state: BaseState) -> Dict[str, Any]:
    start_time = time.time()
    subgraph_input = {
        "messages": state["messages"],
        "decision": [],
        "quotes": [],
        "output": ""
    }
    result = await subgraph1.ainvoke(subgraph_input)
    end_time = time.time()
    print("\nsub1")
    print(result["output"])
    return {"output1": result["output"], "execution_time1": end_time - start_time}


async def run_subgraph2(state: BaseState) -> Dict[str, Any]:
    start_time = time.time()
    subgraph_input = {
        "messages": state["messages"],
        "decision": [],
        "quotes": [],
        "output": ""
    }
    result = await subgraph2.ainvoke(subgraph_input)
    end_time = time.time()
    print("\nsub2")
    print(result["output"])
    return {"output2": result["output"], "execution_time2": end_time - start_time}


def excel_save(df: pd.DataFrame):
    with pd.ExcelWriter("conversation_log.xlsx", engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Sheet1')

        # 获取工作簿和工作表对象
        workbook = writer.book
        worksheet = writer.sheets['Sheet1']

        # 设置单元格垂直居中
        cell_format = workbook.add_format({
            'valign': 'vcenter',
            'text_wrap': True  # 自动换行
        })

        # 设置列宽（单位：字符宽度）
        column_widths = {
            'A': 20,  # Timestamp
            'B': 50,  # Messages
            'C': 200,  # Output1
            'D': 15,  # ExecutionTime1
            'E': 200,  # Output2
            'F': 15  # ExecutionTime2
        }
        for col, width in column_widths.items():
            worksheet.set_column(f'{col}:{col}', width, cell_format)

        # 设置行高（单位：磅）
        row_height = 400
        for row in range(1, len(df) + 1):  # +1 包含标题行
            worksheet.set_row(row, row_height)




def merge_results(state: BaseState):
    # 准备要保存的数据
    messages_content = "\n".join([f"{type(msg).__name__}: {msg.content}" for msg in state.get("messages", [])])
    output1 = state.get("output1", "")
    output2 = state.get("output2", "")
    execution_time1 = state.get("execution_time1", 0)  # 默认值0
    execution_time2 = state.get("execution_time2", 0)  # 默认值0
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 创建新数据行
    new_row = {
        "Timestamp": timestamp,
        "Messages": messages_content,
        "Output1": output1,
        "ExecutionTime1-(s)": execution_time1,
        "Output2": output2,
        "ExecutionTime2-(s)": execution_time2
    }

    expected_columns = ["Timestamp", "Messages", "Output1", "ExecutionTime1-(s)", "Output2", "ExecutionTime2-(s)"]

    # 尝试读取现有Excel文件
    try:
        # 显式指定引擎为openpyxl
        df = pd.read_excel("conversation_log.xlsx", engine='openpyxl')
        # 确保列名一致
        if not all(col in df.columns for col in expected_columns):
            df = pd.DataFrame(columns=expected_columns)
    except (FileNotFoundError, ValueError):
        # 如果文件不存在或无法读取，创建新的DataFrame
        df = pd.DataFrame(columns=expected_columns)

    # 添加新行
    new_df = pd.DataFrame([new_row], columns=expected_columns)
    df = pd.concat([df, new_df], ignore_index=True)

    # 保存到Excel文件，显式指定引擎
    # df.to_excel("conversation_log.xlsx", index=False, engine='openpyxl')
    excel_save(df)
    return state


from langgraph.graph import StateGraph
from langgraph.graph import START, END

# 创建子图1
graph_builder1 = StateGraph(VAState)
graph_builder1.add_node("routing", routing_llm)
graph_builder1.add_node("getQuotes", getQuotes)
graph_builder1.add_node("chat", chat)
graph_builder1.add_edge("routing", "getQuotes")
graph_builder1.add_edge("getQuotes", "chat")
graph_builder1.set_entry_point("routing")
graph_builder1.set_finish_point("chat")
subgraph1 = graph_builder1.compile()

# 创建子图2
graph_builder2 = StateGraph(VAState)
graph_builder2.add_node("Qwen3_AWQ", subgraph_Qwen3_AWQ)
graph_builder2.set_entry_point("Qwen3_AWQ")
graph_builder2.set_finish_point("Qwen3_AWQ")
subgraph2 = graph_builder2.compile()

# 创建父图
parent_builder = StateGraph(BaseState)
parent_builder.add_node("parent_node", parent_graph_node)
parent_builder.add_node("run_subgraph1", run_subgraph1)
parent_builder.add_node("run_subgraph2", run_subgraph2)
parent_builder.add_node("merge_results", merge_results)

# 设置边连接
parent_builder.add_edge(START, "parent_node")
parent_builder.add_edge("parent_node", "run_subgraph1")
parent_builder.add_edge("parent_node", "run_subgraph2")
parent_builder.add_edge("run_subgraph1", "merge_results")
parent_builder.add_edge("run_subgraph2", "merge_results")
parent_builder.add_edge("merge_results", END)

parent_graph = parent_builder.compile()


async def arun(messages: List[BaseMessage]) -> AsyncGenerator[Union[tuple[str, str], tuple[str, Dict[str, Any]]], None]:
    initial_state = {
        "messages": messages,
        "output1": None,
        "output2": None,
        "execution_time1": 0,
        "execution_time2": 0
    }

    async for mode, chunk in parent_graph.astream(initial_state, stream_mode=["values", "messages"]):
        if mode == "values":
            yield ("values", chunk)
        elif mode == "messages":
            chunk, info = chunk
            yield ("outputs", chunk.content)

    # async for event in parent_graph.astream(initial_state):
    #     if "output" in event:
    #         yield ("output", event["output"])
    #     elif any(key in event for key in ["output1", "output2", "subgraph1_result", "subgraph2_result"]):
    #         yield ("values", event)


async def main():
    messages = [HumanMessage(content="首都师范大学信息工程学院陈文龙老师是教授吗？并给我一下他最近参加的活动")]

    async for type, chunk in arun(messages):
        if type == "outputs":
            print(chunk, end="", flush=True)
        elif type == "values":
            print(f"\nIntermediate values: {chunk}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())