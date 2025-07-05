"""
此.py文件用于练习使用Subgraphs，目前并无实际作用
"""

from langgraph.graph import StateGraph
from typing import Dict, Any, List

# 定义状态类型
class ParallelState(Dict[str, Any]):
    input: str
    result_a: str = None
    result_b: str = None
    final_result: Dict = None

# 创建状态图
workflow = StateGraph(ParallelState)

# 添加子图节点
def subgraph_a(state: ParallelState):
    return {"result_a": f"Processed {state['input']} in A"}

def subgraph_b(state: ParallelState):
    return {"result_b": f"Processed {state['input']} in B"}

workflow.add_node("subgraph_a", subgraph_a)
workflow.add_node("subgraph_b", subgraph_b)

# 添加合并节点
def merge_results(state: ParallelState):
    return {
        "final_result": {
            "from_a": state["result_a"],
            "from_b": state["result_b"]
        }
    }
workflow.add_node("merge_results", merge_results)

# 设置并行执行路径
workflow.add_edge("subgraph_a", "merge_results")
workflow.add_edge("subgraph_b", "merge_results")

# 设置入口点（需要先添加一个起始节点）
@workflow.add_node
def start_node(state: ParallelState):
    return state  # 只是传递状态

workflow.set_entry_point("start_node")
workflow.add_edge("start_node", "subgraph_a")
workflow.add_edge("start_node", "subgraph_b")

workflow.set_finish_point("merge_results")

# 编译并运行
app = workflow.compile()

for chunk in app.stream({"input": "parallel test"}):
    print(chunk)