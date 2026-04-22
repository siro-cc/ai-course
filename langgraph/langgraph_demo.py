from typing import List, TypedDict


class AgentState(TypedDict):
    messages: List[str]
    current_task: str
    final_answer: str


def planner_node(state: AgentState) -> AgentState:
    """根据当前任务制定计划，并更新状态"""
    current_task = state["current_task"]
    plan = f"为任务'{current_task}' 生成的计划..."
    state["messages"].append(plan)
    return state


def executor_node(state: AgentState) -> AgentState:
    latest_plan = state["messages"][-1]
    result = f"执行计划'{latest_plan}' 的结果..."
    state["messages"].append(result)
    return state


def should_continue(state: AgentState) -> str:
    if len(state["messages"]) < 3:
        return "continue_to_planner"
    else:
        state["final_answer"] = state["messages"][-1]
        return "end_workflow"


from langgraph.graph import StateGraph, END

workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)

workflow.set_entry_point("planner")

workflow.add_edge("planner", "executor")

workflow.add_conditional_edges(
    "executor", should_continue, {"continue_to_planner": "planner", "end_workflow": END}
)

app = workflow.compile()

inputs = {"current_task": "分析最近的AI行业新闻", "messages": []}
for event in app.stream(inputs):
    print(event)
