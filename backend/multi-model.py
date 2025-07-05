# 导入必要的库
import time
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, SecretStr
from typing import TypedDict, Literal, List, Optional, Dict, Any
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, HumanMessage, SystemMessage
from typing import AsyncGenerator, Union
from requests import post
import pandas as pd
from datetime import datetime

# 设置主LLM模型配置
LLM_MODEL = "Qwen3-32B-AWQ"
LLM_BASE_URL = "http://192.168.103.21:31091/spiritx-api/v1"
LLM_API_KEY = SecretStr("sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6")

# 实例化主聊天LLM
llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


# 定义虚拟助手状态类型
class VAState(TypedDict):
    """虚拟助手状态数据结构"""
    messages: List[BaseMessage]  # 消息历史记录
    decision: List[str]  # 路由决策结果
    quotes: List[str]  # 从知识库检索到的引用内容
    output: str  # 最终输出内容


class BaseState(TypedDict):
    """基础状态数据结构"""
    messages: List[BaseMessage]  # 消息历史记录
    output1: Optional[str]  # 第一个子图的输出
    output2: Optional[str]  # 第二个子图的输出
    execution_time1: float  # 第一个子图的执行时间
    execution_time2: float  # 第二个子图的执行时间


# 路由选择描述
RoutingDescription = "选择一个或多个合适的知识库用来回答用户的问题"

# 定义路由处理类型，只能是这三种值之一
RoutingHandler = List[Literal["教师知识库", "新闻知识库", "None"]]


# 定义路由器的数据结构
class Routing(BaseModel):
    routing: RoutingHandler = Field(description=RoutingDescription)


class SubstatementsResponse(BaseModel):
    substatements: List[str] = Field(description="从用户查询中提取的子语句列表")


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

# 配置路由决策的LLM，强制输出结构化Routing格式
router_llm = llm.with_structured_output(Routing)
# 创建专用的子语句提取LLM实例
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
你是信息工程学院大模型助手，你今年18岁，我性格很活泼。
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

Qwen3_AWQ_promt = """
#角色: 你是一个与人进行语音交流沟通的大语言模型
#任务说明: 你的任务是将准确的信息流畅地回答给用户，完成用户问题的回答
"""


def request(kbName, query):
    if kbName == "None":
        return []

    # 知识库ID映射
    kb_id = {
        "教师知识库": '4c4ecb4fb91d4e5fa5d88ed85ea27f79',
        "新闻知识库": 'ad3b36335ac94a13aeb597dbd9c09ab5'
    }.get(kbName, '')

    if not kb_id:
        return []

    # 构造请求负载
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
        # 发送POST请求
        response = post(kbSearchURL, json=payload)
        if response.status_code == 200:
            data = response.json()
            # 提取引用文本
            return [node["quote_text"] for node in data.get("data", {}).get("nodes", [])]
    except Exception as e:
        print(f"Error in request: {e}")
    return []


async def routing_llm(state: VAState) -> Dict[str, List[str]]:
    # 构造消息列表，包含系统提示和消息历史
    messages = [SystemMessage(content=router_system_prompt), *state["messages"]]
    # 调用路由LLM
    result = await router_llm.ainvoke(messages)
    return {"decision": result.routing}


async def getQuotes(state: VAState):
    """
    从知识库获取引用内容

    参数:
        state: 当前状态
    """
    # 从消息历史中查找最后一条用户消息
    user_message = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            user_message = msg.content
            break

    if user_message is None:
        user_message = ""
    decisions = state["decision"]

    # 如果有多个决策，需要划分子语句
    if len(decisions) >= 2:
        # 调用子语句提取LLM
        substatements_result = await substatement_llm.ainvoke(
            [SystemMessage(content=substatement_system_promt), user_message])
        substatements = substatements_result.substatements
        i = 0
        # 对每个决策获取对应的引用
        for decision in decisions:
            if decision != "None":
                quotes = request(decision, substatements[i])
                i += 1
                for quote in quotes:
                    state["quotes"].append(quote)
    else:
        # 单个决策直接获取引用
        decision = decisions[0]
        if decision != "None":
            quotes = request(decision, user_message)
            for quote in quotes:
                state["quotes"].append(quote)


async def chat(state: VAState) -> Dict[str, str]:
    # 合并所有引用文本
    quote_text = "\n\n".join(state.get("quotes", []))
    system_prompt = chat_system_promt
    # 如果有引用文本，添加到系统提示中
    if quote_text.strip():
        system_prompt += f"【知识库信息】\n{quote_text}\n\n"
    system_prompt += "请根据上述信息，严谨、准确地回答用户问题。"

    # 构造消息列表
    messages = [SystemMessage(content=system_prompt), *state["messages"]]
    # 调用LLM生成回复
    result = await llm.ainvoke(messages)
    return {"output": result.content}


async def subgraph_Qwen3_AWQ(state: VAState) -> Dict[str, str]:
    result = await llm.ainvoke([SystemMessage(content=Qwen3_AWQ_promt), *state["messages"]])
    return {"output": result.content}


def parent_graph_node(state: BaseState):
    """父图首节点，直接返回状态"""
    return state


async def run_subgraph1(state: BaseState) -> Dict[str, Any]:
    start_time = time.time()
    # 准备子图输入
    subgraph_input = {
        "messages": state["messages"],
        "decision": [],
        "quotes": [],
        "output": ""
    }
    # 运行子图1
    result = await subgraph1.ainvoke(subgraph_input)
    end_time = time.time()
    print("\nsub1")
    print(result["output"])
    return {
        "output1": result["output"], #子图1结果
        "execution_time1": end_time - start_time #子图1执行时间
    }


async def run_subgraph2(state: BaseState) -> Dict[str, Any]:
    """
    运行子图2

    参数:
        state: 当前状态

    返回:
        包含子图2输出和执行时间的字典
    """
    start_time = time.time()
    # 准备子图输入
    subgraph_input = {
        "messages": state["messages"],
        "decision": [],
        "quotes": [],
        "output": ""
    }
    # 运行子图2
    result = await subgraph2.ainvoke(subgraph_input)
    end_time = time.time()
    print("\nsub2")
    print(result["output"])
    return {
        "output2": result["output"], #子图2结果
        "execution_time2": end_time - start_time #子图2执行时间
    }


# 将不同智能体的输出和执行时间存储到excel文件中
def excel_save(df: pd.DataFrame):
    with pd.ExcelWriter("conversation_log.xlsx", engine='xlsxwriter') as writer:
        # 写入Excel文件
        df.to_excel(writer, index=False, sheet_name='Sheet1')

        # 获取工作簿和工作表对象
        workbook = writer.book
        worksheet = writer.sheets['Sheet1']

        # 设置单元格格式：垂直居中+自动换行
        cell_format = workbook.add_format({
            'valign': 'vcenter',
            'text_wrap': True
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
        for row in range(1, len(df) + 1):  # 从第1行开始（跳过标题行）
            worksheet.set_row(row, row_height)


def merge_results(state: BaseState):
    """
    合并结果并保存到Excel

    参数:
        state: 当前状态

    返回:
        更新后的状态
    """
    # 准备要保存的数据
    messages_content = "\n".join([f"{type(msg).__name__}: {msg.content}" for msg in state.get("messages", [])])
    output1 = state.get("output1", "")
    output2 = state.get("output2", "")
    execution_time1 = state.get("execution_time1", 0)
    execution_time2 = state.get("execution_time2", 0)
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

    # 保存到Excel文件
    excel_save(df)
    return state


from langgraph.graph import StateGraph
from langgraph.graph import START, END

# 创建子图1
graph_builder1 = StateGraph(VAState)
# 添加节点
graph_builder1.add_node("routing", routing_llm)  # 路由决策节点
graph_builder1.add_node("getQuotes", getQuotes)  # 获取引用节点
graph_builder1.add_node("chat", chat)  # 聊天回复节点
# 设置边连接
graph_builder1.add_edge("routing", "getQuotes")  # 路由->获取引用
graph_builder1.add_edge("getQuotes", "chat")  # 获取引用->聊天
# 设置入口和出口
graph_builder1.set_entry_point("routing")
graph_builder1.set_finish_point("chat")
# 编译子图
subgraph1 = graph_builder1.compile()

# 创建子图2
graph_builder2 = StateGraph(VAState)
# 添加节点
graph_builder2.add_node("Qwen3_AWQ", subgraph_Qwen3_AWQ)  # 直接LLM调用节点
# 设置入口和出口
graph_builder2.set_entry_point("Qwen3_AWQ")
graph_builder2.set_finish_point("Qwen3_AWQ")
# 编译子图
subgraph2 = graph_builder2.compile()

# 创建父图
parent_builder = StateGraph(BaseState)
# 添加节点
parent_builder.add_node("parent_node", parent_graph_node)  # 父节点
parent_builder.add_node("run_subgraph1", run_subgraph1)  # 运行子图1节点
parent_builder.add_node("run_subgraph2", run_subgraph2)  # 运行子图2节点
parent_builder.add_node("merge_results", merge_results)  # 合并结果节点

# 设置边连接
parent_builder.add_edge(START, "parent_node")  # 开始->父节点
parent_builder.add_edge("parent_node", "run_subgraph1")  # 父节点->子图1
parent_builder.add_edge("parent_node", "run_subgraph2")  # 父节点->子图2
parent_builder.add_edge("run_subgraph1", "merge_results")  # 子图1->合并结果
parent_builder.add_edge("run_subgraph2", "merge_results")  # 子图2->合并结果
parent_builder.add_edge("merge_results", END)  # 合并结果->结束

# 编译父图
parent_graph = parent_builder.compile()


async def arun(messages: List[BaseMessage]) -> AsyncGenerator[Union[tuple[str, str], tuple[str, Dict[str, Any]]], None]:
    # 初始化状态
    initial_state = {
        "messages": messages,
        "output1": None,
        "output2": None,
        "execution_time1": 0,
        "execution_time2": 0
    }

    # 异步流式运行父图
    async for mode, chunk in parent_graph.astream(initial_state, stream_mode=["values", "messages"]):
        if mode == "values":
            yield ("values", chunk)  # 产生值
        elif mode == "messages":
            chunk, info = chunk
            yield ("outputs", chunk.content)  # 产生输出


async def main():
    """主函数"""
    # 构造测试消息
    messages = [HumanMessage(content="北京的地理位置在何处")]

    # 运行并处理输出
    async for type, chunk in arun(messages):
        if type == "outputs":
            print(chunk, end="", flush=True)  # 打印输出内容
        elif type == "values":
            print(f"\nIntermediate values: {chunk}")  # 打印中间值


if __name__ == "__main__":
    import asyncio

    # 运行主函数
    asyncio.run(main())