import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

ENDPOINT_URL = os.environ.get("ENDPOINT_URL", "https://47renim63tivpbtha5er4p3hqi0yrtwi.lambda-url.eu-north-1.on.aws")
ENDPOINT_KEY = os.environ.get("ENDPOINT_KEY", "")

st.set_page_config(page_title="LiteratureExplorer", page_icon="📚", layout="centered")

st.title("LiteratureExplorer")
st.caption("AI Engineering Knowledge Base — Interactive Demo")

question = st.text_input("Ask a question", placeholder="What is WOLF?")

if st.button("Ask", type="primary") or question:
    if not question.strip():
        st.warning("Please enter a question.")
    elif not ENDPOINT_KEY:
        st.error("API key not configured.")
    else:
        with st.spinner("Thinking..."):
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

                st.subheader("Answer")
                st.write(answer)

                if contexts:
                    st.subheader("Retrieved Sources")
                    for c in contexts[:5]:
                        st.markdown(f"- `{c.get('source', 'Unknown')}` (score: {c.get('score', 0):.3f})")
            except Exception as e:
                st.error(f"Error: {e}")

st.divider()
st.caption("Demo of the LiteratureExplorer RAG endpoint")