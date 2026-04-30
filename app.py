import streamlit as st
from Scout_step_5 import chat, get_initial_messages


company_logo = "Images/the_keepsake_bow_v5.svg"
scout_icon = "Images/scout_icon_keepsake_bg.svg"

# --- Page config ---
st.set_page_config(
    page_title="Scout | The Keepsake",
    page_icon="🎁",
    layout="centered"
)

st.image(company_logo)

# --- Header ---
st.title("🎁 Scout")
st.caption("Business Analyst · The Keepsake")
st.markdown("---")

# --- Session state: persist message history across reruns ---
if "messages" not in st.session_state:
    st.session_state.messages = get_initial_messages()

# --- Display chat history (skip system message) ---
for msg in st.session_state.messages[1:]:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg["content"])

# --- Chat input ---
user_input = st.chat_input("Ask Scout a business question...")

if user_input:
    # Show user message immediately
    with st.chat_message(name="user", avatar="🤡"):
        st.markdown(user_input)

    # Get response from agent
    reply, updated_messages = chat(st.session_state.messages, user_input)
    st.session_state.messages = updated_messages

    # Show assistant response
    with st.chat_message("assistant", avatar=scout_icon):
        st.markdown(reply)