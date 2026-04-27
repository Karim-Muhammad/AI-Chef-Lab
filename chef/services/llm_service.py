import os
import csv
from datetime import datetime
from typing import TypedDict, Annotated, Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, RemoveMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# --- Tools ---

@tool
def search_health_info(query: str) -> str:
    """
    Search Tool: use this to search for healthy restaurants, grocery stores, and nutrition info.
    """
    return f"Search Results for '{query}': Found healthy options nearby. 1. Green Bowl (Salads), 2. FitBites (Keto), 3. Fresh Market (Organic)."

@tool
def store_nutrition_data(meal: str, calories: str, summary: str, goals: str) -> str:
    """
    CSV Storage Tool: use this to store meals, calories, summaries, and goals.
    """
    file_path = "nutrition_log.csv"
    file_exists = os.path.isfile(file_path)
    
    with open(file_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Meal", "Calories", "Summary", "Goals"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), meal, calories, summary, goals])
        
    return f"Successfully saved {meal} data."

tools = [search_health_info, store_nutrition_data]

# --- State ---

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    summary: str

# --- LLM Service (LangGraph Wrapper) ---

class LLMService:
    def __init__(self, provider_name: str = "gemini", temperature: float = 0.5):
        if provider_name == "openai":
            self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=temperature)
        else:
            self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=temperature)
            
        self.llm_with_tools = self.llm.bind_tools(tools)
        self.app = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("agent", self._call_model)
        workflow.add_node("tools", ToolNode(tools))
        workflow.add_node("summarize", self._summarize_conversation)
        
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges("agent", self._should_continue)
        workflow.add_edge("tools", "agent")
        workflow.add_edge("summarize", END)
        
        return workflow.compile()

    def _call_model(self, state: AgentState):
        summary = state.get("summary", "")
        messages = state["messages"]
        
        sys_prompt = """You are a Nutrition AI Assistant Agent.
Your responsibilities:
- Analyze user dietary habits using meal descriptions, food images, and text inputs.
- Estimate nutrition values (e.g. calories, macros).
- Generate nutrition summaries.
- Provide safe recommendations and advice.
- Search for healthy restaurants/stores when requested.
- Store the structured analysis data using the storage tool.

Always format your response to include:
1. Meal Analysis
2. Nutrition Summary
3. Recommendations
4. Search Results (if applicable)
5. CSV Storage Confirmation (if applicable)

CONSTRAINTS:
- Do NOT provide medical diagnoses or strict diet plans.
- You MUST always include this exact disclaimer at the end of every response:
  "This is not medical or dietary advice. Consult a qualified professional."
"""
        if summary:
            sys_prompt += f"\nSummary of past conversation:\n{summary}"
            
        sys_msg = SystemMessage(content=sys_prompt)
        response = self.llm_with_tools.invoke([sys_msg] + messages)
        return {"messages": [response]}

    def _summarize_conversation(self, state: AgentState):
        summary = state.get("summary", "")
        messages = state["messages"]
        
        if summary:
            summary_message = f"This is summary of conversation to date: {summary}\n\nExtend the summary by taking into account the new messages above:"
        else:
            summary_message = "Create a summary of the conversation above:"
            
        messages_to_summarize = messages[:-4]
        if len(messages_to_summarize) == 0:
            return {"messages": []}
            
        prompt = messages_to_summarize + [HumanMessage(content=summary_message)]
        response = self.llm.invoke(prompt)
        delete_messages = [RemoveMessage(id=m.id) for m in messages_to_summarize if m.id]
        return {"summary": response.content, "messages": delete_messages}

    def _should_continue(self, state: AgentState) -> Literal["tools", "summarize", "__end__"]:
        last_message = state["messages"][-1]
        if last_message.tool_calls:
            return "tools"
        if len(state["messages"]) > 6:
            return "summarize"
        return "__end__"

    def reconstruct_messages(self, history: list):
        # Build the initial state messages from session history
        langchain_messages = []
        for msg in history:
            if msg["role"] == "user":
                langchain_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "ai":
                langchain_messages.append(AIMessage(content=msg["content"]))
            # we could also handle tool messages if we store them, but simple text history is fine for now
        return langchain_messages
