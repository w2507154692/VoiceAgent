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
    messages: list[BaseMessage]   # 消息历史（对话上下文）
    keywords: dict               # 处理结果
    quotes: list[str]  # 知识库检索结果
    output: str                   # 最终输出内容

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
- 你是一个资深的用户问题预处理专家，擅长拆分用户的子问题和分析问题的领域。
- 你要先后执行两个任务，将第一个任务的输出作为第二个任务的输入。
# 任务
## 任务1
### 任务说明：从用户的问题中提炼出一个或多个适合知识库检索的子问题，要求子问题在保留完整提问信息的同时尽可能规范、精简，适合检索。
### 例子：
1.  问题：陈文龙教授是什么职称？他最近有什么新闻？
    回答：["陈文龙教授什么职称？", "陈文龙教授最近有什么新闻？"]
    // 对多重并列提问进行拆分
2.  问题：信工学院很厉害，请问信工学院有多少名学生？
    回答：["信工学院有多少名学生？"]
    // 去除非问题性句子
3.  问题：你好，我想知道首师大一共有几个校区？谢谢！
    回答：["首师大有几个校区？"]
    // 去除废话或寒暄语
4.  问题：首师大去年和今年的新闻分别有哪些？
    回答：["首师大去年有什么新闻？", "首师大今年有什么新闻？"]
    // 对不同对象或时间的问题拆分
5.  问题：学院领导和校长是谁？
    回答：["首师大去年有什么新闻？", "首师大今年有什么新闻？"]
    // 补全简称、别称、或者指代
6.  问题：他是哪一届的学生？
    回答：["他是哪一届的学生？"]（若上下文有“他”的具体指代，需补全）
    // 补全简称、别称、或者指代
7.  问题：我忘了信工学院的地址了，能告诉我吗？
    回答：["信工学院地址是什么？"]
    // 规范口语化问题
8.  问题：陈文龙教授今年多大？
    回答：["陈文龙教授基本信息是什么？"]
    // 对较为精确的问题扩大问题范围
## 任务2
### 任务说明：将每个拆分得到的子问题与某一个知识库相关联对应，用于查询。知识库判断逻辑
- "信工新闻": 对应有关学院新闻的问题，包含学院的新闻、某个教师的新闻等信息。
- "首师大信息": 对应有关首都师范大学基本信息的问题，包含校区、领导等组织机构信息，学校的概况等信息。
- "信工教师": 对应有关信息工程学院的某个教师信息的问题，包含教师的基本信息、简历等固定信息。
- "信工学生": 对应有关信息工程学院的学生情况的问题，包含学生信息虚拟表格、班级、成绩等动态信息。
- "信工基本信息": 对应有关信息工程学院组织机构和概况的问题，包含专业设置、领导信息、社会服务、合作交流等固定信息。
- "首师大新闻": 对应有关首都师范念大学焦点新闻和通知公告的问题，包含首都师范大学的新闻、各类会议、社会活动等信息。
### 例子：
1.  子问题：学院最近的新闻有哪些？|陈文龙教授最近的新闻有哪些？
    回答："信工新闻"
2.  子问题：首师大有哪些校区？|首师大的校长是谁？  
    回答："首师大信息"
3.  子问题：陈文龙教授的基本信息是什么？
    回答："信工教师"
4.  子问题：23届学生的基本信息是什么？|23届有哪些学生竞赛获奖了？
    回答："信工学生"
5.  子问题：信工学院对外有哪些合作交流项目？|信工的院长是谁？  
    回答："信工基本信息"
6.  子问题：首师大最近有哪些新闻？|首师大最近发了哪些通知？
    回答："首师大新闻"
# 输出格式
{"<子问题1内容>": "知识库1", "<子问题2内容>": "知识库2"}
例如：{"信工最近有什么新闻？": "信工新闻", "首师大有几个校区？", "首师大信息"}
"""

processor_llm = llm.with_structured_output(Processing)

def processing_llm():
    messages = [SystemMessage(content=processor_system_prompt), HumanMessage(content="该去哪里找白老师的办公室，她今年多大了")]
    # 让路由 LLM 作出决策
    result = processor_llm.invoke(messages)
    # 返回决策结果
    print(result)

if __name__ == "__main__":
    processing_llm()