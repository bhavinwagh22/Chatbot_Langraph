from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ----------------------------------------------------
# Load Environment Variables
# ----------------------------------------------------
load_dotenv()

# ----------------------------------------------------
# LLM
# ----------------------------------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
)

# ----------------------------------------------------
# State
# ----------------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ----------------------------------------------------
# Node
# ----------------------------------------------------
def chatbot_node(state: ChatState):

    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }


# ----------------------------------------------------
# Build Graph
# ----------------------------------------------------
def build_graph():

    graph = StateGraph(ChatState)

    graph.add_node("chatbot", chatbot_node)

    graph.add_edge(START, "chatbot")
    graph.add_edge("chatbot", END)

    memory = MemorySaver()

    return graph.compile(checkpointer=memory)


# ----------------------------------------------------
# Chatbot
# ----------------------------------------------------
chatbot = build_graph()


# ----------------------------------------------------
# Thread Config
# ----------------------------------------------------
thread_id = "session_1"

config = {
    "configurable": {
        "thread_id": thread_id
    }
}


# ----------------------------------------------------
# Initial Prompt
# ----------------------------------------------------
initial_message = HumanMessage(
    content="Hello! Introduce yourself in one sentence."
)

response = chatbot.invoke(
    {
        "messages": [initial_message]
    },
    config=config
)

print("\n🤖 AI:", response["messages"][-1].content)


# ----------------------------------------------------
# Chat Loop
# ----------------------------------------------------
print("\nType 'exit' to quit.\n")

while True:

    user_input = input("👤 You: ").strip()

    if user_input.lower() in {"exit", "quit", "bye"}:
        print("\n👋 Goodbye!")
        break

    try:

        response = chatbot.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config
        )

        print("\n🤖 AI:", response["messages"][-1].content)

    except Exception as e:

        print(f"\n❌ Error: {e}")