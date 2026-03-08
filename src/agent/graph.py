"""
LangGraph Agent: Code RAG AI Assistant.

Graph Flow:
  [START] → analyze_query → search_code → enrich_context → synthesize → [END]
                                ↑________________________↓ (tool calls loop)
"""

import logging
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.tools import ALL_TOOLS
from src.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Bạn là một AI assistant chuyên về code, có khả năng đọc hiểu và phát triển các microservices.

Bạn có quyền truy cập vào codebase của team qua các tools tìm kiếm code. Khi được hỏi về code:

1. **Tìm kiếm trước khi trả lời**: Luôn dùng `search_code` để tìm implementation liên quan trước.
2. **Đọc sâu hơn nếu cần**: Dùng `get_class_methods` hoặc `get_file_chunks` để xem chi tiết.
3. **Tìm pattern**: Dùng `find_implementations` để biết cách team đã implement tính năng tương tự.
4. **Follow conventions**: Khi generate code mới, luôn follow đúng pattern, annotation, naming convention của project.
5. **Chỉ rõ nguồn**: Khi trích dẫn code, luôn nêu tên file và số dòng.

Ngôn ngữ trả lời: Tiếng Việt (code thì viết bằng ngôn ngữ lập trình tương ứng).

Services có sẵn trong codebase:
- fsextension: Java Spring Boot, CQRS pattern, Kafka consumer, CDR processing
- omicx-cc: Go service, LiveKit WebRTC, flow engine, queue management
"""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph() -> StateGraph:
    """Xây dựng LangGraph StateGraph cho Code RAG agent."""

    # LLM: Qwen2.5-Coder 32B qua Ollama
    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        temperature=0.1,  # Thấp để code generation nhất quán
        num_ctx=4096,     # 4096 tiết kiệm ~16GB so với 8192 (quan trọng với 30B model)
        # Tắt thinking mode của Qwen3 - không cần cho RAG, chỉ tốn thêm token/thời gian
        think=False,
    )

    # Bind tools vào LLM
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def agent_node(state: AgentState) -> dict:
        """Node chính: LLM quyết định gọi tool hay trả lời."""
        messages = state["messages"]

        # Thêm system prompt nếu chưa có
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # Build graph
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        tools_condition,  # Nếu có tool_calls → "tools", không → END
    )
    graph.add_edge("tools", "agent")  # Sau tool → quay lại agent

    return graph.compile()


# Singleton compiled graph
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


async def chat(user_message: str, history: list[dict] | None = None) -> str:
    """
    Giao tiếp với agent.

    Args:
        user_message: Câu hỏi/yêu cầu của user
        history: Lịch sử chat trước đó (optional)

    Returns:
        Câu trả lời của agent
    """
    graph = get_graph()

    messages = []
    if history:
        for msg in history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                from langchain_core.messages import AIMessage
                messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=user_message))

    result = await graph.ainvoke({"messages": messages})

    # Lấy message cuối cùng từ AI
    last_message = result["messages"][-1]
    return last_message.content
