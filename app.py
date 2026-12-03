import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

ENDPOINT_URL = os.environ.get("ENDPOINT_URL", "https://47renim63tivpbtha5er4p3hqi0yrtwi.lambda-url.eu-north-1.on.aws")
ENDPOINT_KEY = os.environ.get("ENDPOINT_KEY", "")

st.set_page_config(
    page_title="LiteratureExplorer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a cleaner, more modern look
st.markdown("""
<style>
    .main {background-color: #0e1117;}
    .stTextInput > div > div > input {
        background-color: #1e2130;
        color: white;
        border-radius: 12px;
        border: 1px solid #3a3f5c;
        padding: 12px;
    }
    .stButton > button {
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        color: white;
        border-radius: 12px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.4);
    }
    .answer-box {
        background: #1e2130;
        padding: 20px;
        border-radius: 16px;
        border: 1px solid #3a3f5c;
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    h1 {font-weight: 700;}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align: center;'>LiteratureExplorer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #a0aec0;'>AI Engineering Knowledge Base — Interactive Demo</p>", unsafe_allow_html=True)
st.write("")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    question = st.text_input("", placeholder="Ask anything about AI Engineering papers...", label_visibility="collapsed")
    ask = st.button("Ask", use_container_width=True)

if ask and question.strip():
    if not ENDPOINT_KEY:
        st.error("API key not configured.")
    else:
        with st.spinner("Retrieving and generating..."):
            try:
                r = requests.post(
                    f"{ENDPOINT_URL}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {ENDPOINT_KEY}", "Content-Type": "application/json"},
                    json={"messages": [{"role": "user", "content": question}]},
                    timeout=90
                )
                data = r.json()
                answer = data["choices"][0]["message"]["content"]
                contexts = data.get("contexts", [])

                st.markdown('<div class="answer-box">', unsafe_allow_html=True)
                st.subheader("Answer")
                st.write(answer)
                st.markdown('</div>', unsafe_allow_html=True)

                if contexts:
                    st.write("")
                    st.subheader("Retrieved Sources")
                    for c in contexts[:5]:
                        st.markdown(f"• `{c.get('source', 'Unknown')}` — score: `{c.get('score', 0):.3f}`")
            except Exception as e:
                st.error(f"Error: {e}")

st.write("")
st.markdown("---")
st.caption("Demo of the LiteratureExplorer RAG system • Evaluation project")