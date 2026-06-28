import streamlit as st
from langchain_core.messages import HumanMessage
from chatbot import chatbot

st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------- CSS ----------
st.markdown("""
<style>

.block-container{
    padding-top:2rem;
}

.stChatMessage{
    border-radius:12px;
    padding:10px;
}

.main-title{
    text-align:center;
    font-size:38px;
    font-weight:700;
}

.subtitle{
    text-align:center;
    color:gray;
    margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown(
    "<div class='main-title'>🤖 LangGraph Chatbot</div>",
    unsafe_allow_html=True,
)

st.markdown(
    "<div class='subtitle'>Powered by LangGraph + Groq</div>",
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
st.sidebar.title("⚙ Settings")

thread_id = st.sidebar.selectbox(
    "Memory Session",
    [
        "Session-1",
        "Session-2",
        "Session-3"
    ]
)

if st.sidebar.button("🗑 Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# ---------- Session ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Display Chat ----------
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------- Input ----------
prompt = st.chat_input("Ask me anything...")

if prompt:

    st.session_state.messages.append(
        {
            "role":"user",
            "content":prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    config = {
        "configurable":{
            "thread_id":thread_id
        }
    }

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = chatbot.invoke(
                {
                    "messages":[
                        HumanMessage(content=prompt)
                    ]
                },
                config=config
            )

            answer = response["messages"][-1].content

            st.markdown(answer)

    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )