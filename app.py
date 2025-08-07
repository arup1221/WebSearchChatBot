import streamlit as st
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict
from typing import Annotated, List
import os
from dotenv import load_dotenv
import re
import datetime

################################# Load .env ##################################

load_dotenv()
os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
os.environ["TAVILY_API_KEY"]=os.getenv("TAVILY_API_KEY")
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGSMITH_PROJECT"]=os.getenv("LANGSMITH_PROJECT")
os.environ["LANGSMITH_ENDPOINT"]=os.getenv("LANGSMITH_ENDPOINT")


################################# Setup Tools ##################################

api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=500)
api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=500)
arxiv = ArxivQueryRun(api_wrapper=api_wrapper_arxiv)
wiki = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)
tavily = TavilySearchResults()
tools = [arxiv, wiki, tavily]

################################# LLM + Tools ##################################
llm = ChatGroq(model="deepseek-r1-distill-llama-70b")
llm_with_tools = llm.bind_tools(tools)


################################# Define Graph State ##################################
class State(TypedDict):
    messages: Annotated[List[HumanMessage], add_messages]

def tool_calling_llm(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

################################# Build Graph ##################################
builder = StateGraph(State)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "tool_calling_llm")
builder.add_conditional_edges("tool_calling_llm", tools_condition)
builder.add_edge("tools", END)
graph = builder.compile()

################################# Streamlit UI ##################################
st.set_page_config(page_title="AI WEB Chatbot", layout="wide")
st.title("🤖 AI Chatbot with Web + LLM Search + Arxiv + Wikipedia")

################################# Session state for chat ##################################
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

col1, col2 = st.columns(2)
with col1:
    if st.button("🧹 Clear Chat"):
        st.session_state.chat_history = []
with col2:
    if st.download_button(
        label="⬇️ Download Chat",
        data="\n".join([f"User: {m.content}" if isinstance(m, HumanMessage) else f"Bot: {m.content}" for m in st.session_state.chat_history]),
        file_name=f"chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain"
    ):
        pass
    

################################# Formatting and Display ##################################
def render_message(message):
    if isinstance(message, HumanMessage):
        with st.chat_message("user", avatar="🧑"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant", avatar="🤖"):
            formatted = re.sub(r'(https?://[^\s\]]+)', r'[\1](\1)', message.content if isinstance(message.content, str) else str(message.content))
            st.markdown(formatted)
    elif isinstance(message, ToolMessage):
        with st.chat_message("tool", avatar="🛠️"):
            try:                
                data = eval(message.content) if isinstance(message.content, str) else message.content
                if isinstance(data, list):
                    with st.expander("🔍 Tool Results", expanded=True):
                        for result in data:
                            if isinstance(result, dict):
                                st.markdown(f"""<div style="padding: 1rem; border: 1px solid #ccc; border-radius: 12px; margin-bottom: 1rem;">
                                    <h4 style="margin-bottom: 0.3rem;">{result.get("title", "Untitled")}</h4>
                                    <a href="{result.get("url", "#")}" target="_blank" style="color: #007bff;">🔗 Read Full Article</a>
                                    <p style="margin-top: 0.5rem;">{result.get("content", '')[:500]}{'...' if len(result.get("content", '')) > 500 else ''}</p>
                                    <small style="color: #888;">Relevance Score: {round(result.get('score', 0)*100, 2)}%</small>
                                </div>""", unsafe_allow_html=True)
                            else:
                                st.markdown(f"**Result:** {result}")
                else:
                    st.markdown(f"**Tool Output:**\n\n```json\n{data}```")
            except Exception as e:
                st.markdown(f"**Tool Output (raw):**\n\n{message.content}")


user_input = st.chat_input("Ask your question here...")
if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    result = graph.invoke({"messages": st.session_state.chat_history})
    st.session_state.chat_history = result["messages"]


for msg in st.session_state.chat_history:
    render_message(msg)
