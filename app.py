"""LiteratureExplorer – demo UI and evaluation report (Streamlit).

Run:   streamlit run app.py
Needs: ENDPOINT_URL and ENDPOINT_KEY in .env for live questions.
       Without them, the Demo tab still works with the cached answers in raw/answers/.
Pages: Demo (ask the endpoint) · Results (animated dashboard) · Report (full report text)

Every live question is one endpoint request (counts toward the 1,000-request budget),
so identical questions are cached for the session.
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()
ENDPOINT_URL = os.environ.get("ENDPOINT_URL", "").rstrip("/")   # never hard-code (assignment rule)
ENDPOINT_KEY = os.environ.get("ENDPOINT_KEY", "")
REPO_URL = "https://github.com/Leili-M/RAG-System-Evaluation"
RAW_ANSWERS = Path("raw/answers")
TESTSET = Path("testset.csv")

st.set_page_config(page_title="LiteratureExplorer", page_icon="📚", layout="wide")

# ------------------------------------------------------------------ results (from results/*.csv)
RAGAS = [  # type, n, faithfulness, relevancy, ctx precision, ctx recall, factual correctness
    ("factual", 20, .86, .82, .47, .70, .44),
    ("numeric", 10, .40, .67, .54, .60, .30),
    ("multi-hop", 8, .65, .73, .22, .55, .23),
    ("known issue", 7, .23, .14, .20, .29, .06),
    ("false premise", 2, 1.00, .95, .83, 1.00, .56),
    ("all", 47, .64, .68, .42, .60, .32),
    ("all, answered only", 34, .81, .94, .52, .75, .44),
]

# ------------------------------------------------------------------ styling + motion
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lilita+One&family=Barlow+Condensed:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');
:root { --slate:#2F4454; --wine:#2E151B; --rose:#DA7B93; --teal:#376E6F; --deep:#1C3334; --ink:#F4ECEE; }
html, body, [class*="css"], .stMarkdown, p, li { font-family: 'Inter', sans-serif; }
.stApp { background: var(--slate); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
.block-container { position: relative; z-index: 2; }

/* grainy 3D blobs floating in the background */
.blobs { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.blobs span { position: absolute; border-radius: 50%; filter: saturate(1.05);
  animation: drift var(--t, 24s) ease-in-out infinite alternate, morph 14s ease-in-out infinite; }
.blobs .r { background: radial-gradient(circle at 32% 28%, #f1a7ba 0%, var(--rose) 22%, #7a3346 52%, var(--wine) 78%); }
.blobs .g { background: radial-gradient(circle at 34% 30%, #8fd0cd 0%, #4f9a9a 22%, var(--teal) 45%, var(--deep) 80%); }
.blobs .d { background: radial-gradient(circle at 35% 30%, #3f6b6c 0%, var(--deep) 45%, #0c1819 85%); }
@keyframes drift { from { transform: translate(0,0) rotate(0deg); } to { transform: translate(var(--x, 40px), var(--y, -50px)) rotate(25deg); } }
@keyframes morph { 0%,100% { border-radius: 50% 50% 50% 50%; } 33% { border-radius: 58% 42% 55% 45% / 47% 56% 44% 53%; } 66% { border-radius: 44% 56% 46% 54% / 55% 45% 55% 45%; } }
.grain { position: fixed; inset: -50%; z-index: 1; pointer-events: none; opacity: .22; mix-blend-mode: overlay;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.95' numOctaves='3' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");
  animation: grain 1.2s steps(6) infinite; }
@keyframes grain { 0%{transform:translate(0,0)} 25%{transform:translate(-3%,2%)} 50%{transform:translate(2%,-3%)} 75%{transform:translate(-2%,-2%)} 100%{transform:translate(3%,3%)} }

/* typography */
h1.hero { text-align:center; font-family:'Lilita One', cursive; font-weight:400; color:#fff; text-transform:uppercase;
  font-size: clamp(2.6rem, 6vw, 4.6rem); letter-spacing:.02em; margin:.6rem 0 0; line-height:1;
  text-shadow: 0 6px 30px rgba(46,21,27,.55); animation: rise .9s cubic-bezier(.2,.8,.2,1) both; }
p.sub { text-align:center; font-family:'Barlow Condensed', sans-serif; text-transform:uppercase; letter-spacing:.22em;
  color:#e9dfe2; font-size:1.05rem; margin:.5rem 0 2rem; animation: rise .9s .15s cubic-bezier(.2,.8,.2,1) both; }
@keyframes rise { from { opacity:0; transform: translateY(24px); } to { opacity:1; transform:none; } }
.brand { position: fixed; top: 14px; left: 28px; z-index: 5; font-family:'Lilita One', cursive; color:#fff; font-size:1.4rem; letter-spacing:.04em; }

/* cards: any st.container(key="card-...") */
[class*="st-key-card"] { background: rgba(28,51,52,.78); border: 1px solid rgba(218,123,147,.28);
  border-radius: 26px; padding: 26px 30px; box-shadow: 0 24px 60px rgba(12,24,25,.45);
  backdrop-filter: blur(6px); animation: rise .7s cubic-bezier(.2,.8,.2,1) both; }
[class*="st-key-card"] h4 { font-family:'Barlow Condensed', sans-serif; text-transform:uppercase; letter-spacing:.14em; color: var(--rose); }

/* buttons */
.stButton > button, .stDownloadButton > button {
  background: var(--rose); color: var(--wine); border: none; border-radius: 999px;
  font-family:'Barlow Condensed', sans-serif; font-weight:600; font-size:1.05rem; letter-spacing:.14em; text-transform:uppercase;
  transition: transform .25s ease, box-shadow .25s ease, background .25s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { background:#e996ab; color: var(--wine); transform: translateY(-2px); box-shadow: 0 12px 26px rgba(46,21,27,.45); }
[class*="st-key-nav-"] .stButton > button { background: transparent; color:#fff; border: 1px solid rgba(255,255,255,.35); }
[class*="st-key-nav-active"] .stButton > button { background: var(--rose); color: var(--wine); border-color: var(--rose); }

/* inputs and tabs */
.stTextInput input { background: rgba(28,51,52,.85); color: var(--ink); border-radius: 999px; border: 1px solid rgba(218,123,147,.35); padding: .7rem 1.2rem; }
.stTabs [data-baseweb="tab"] { font-family:'Barlow Condensed', sans-serif; text-transform:uppercase; letter-spacing:.12em; }
.stTabs [aria-selected="true"] { color: var(--rose) !important; }

/* source chips */
.chip { display:inline-block; margin:5px 6px 0 0; padding:5px 13px; border-radius:999px; font-size:.8rem;
  background: rgba(55,110,111,.45); border:1px solid rgba(143,208,205,.35); color:#e6f4f3; animation: pop .45s ease both; }
@keyframes pop { from{opacity:0; transform:scale(.8)} to{opacity:1; transform:none} }
.meta { color:#cfc3c7; font-size:.82rem; }

/* report typography */
[class*="st-key-card-report"] h3 { font-family:'Lilita One', cursive; font-weight:400; color:#fff; letter-spacing:.02em; margin-top:1.6rem; }
[class*="st-key-card-report"] h4 { color: var(--rose); margin:1.1rem 0 .2rem; }
[class*="st-key-card-report"] strong { color:#f6c6d2; }
[class*="st-key-card-report"] table { width:100%; }
a.gh { color: var(--rose); text-decoration:none; font-family:'Barlow Condensed', sans-serif; letter-spacing:.14em; text-transform:uppercase; }
</style>
<div class="blobs">
  <span class="r" style="width:300px;height:300px;left:-60px;top:6%;--t:26s;--x:60px;--y:40px"></span>
  <span class="g" style="width:380px;height:380px;left:18%;top:52%;--t:30s;--x:-40px;--y:-60px"></span>
  <span class="d" style="width:220px;height:220px;left:62%;top:-40px;--t:22s;--x:-50px;--y:50px"></span>
  <span class="r" style="width:180px;height:180px;left:78%;top:58%;--t:28s;--x:-60px;--y:-30px"></span>
  <span class="g" style="width:140px;height:140px;left:88%;top:14%;--t:20s;--x:-30px;--y:40px"></span>
  <span class="d" style="width:260px;height:260px;left:-50px;top:70%;--t:34s;--x:50px;--y:-40px"></span>
  <span class="r" style="width:110px;height:110px;left:46%;top:8%;--t:18s;--x:30px;--y:30px"></span>
</div>
<div class="grain"></div>
<div class="brand">LiteratureExplorer</div>
""", unsafe_allow_html=True)


def wide_button(label, key):
    try:
        return st.button(label, key=key, width="stretch")          # newer Streamlit
    except TypeError:
        return st.button(label, key=key, use_container_width=True)  # older Streamlit


# ------------------------------------------------------------------ navigation
if "page" not in st.session_state:
    st.session_state.page = "Demo"
_, nav, _ = st.columns([1, 2, 1])
with nav:
    cols = st.columns(3)
    for col, name in zip(cols, ["Demo", "Results", "Report"]):
        with col:
            key = f"nav-active-{name}" if st.session_state.page == name else f"nav-{name}"
            with st.container(key=key):
                if wide_button(name, key=f"btn-{name}"):
                    st.session_state.page = name
                    st.rerun()


# ------------------------------------------------------------------ helpers
@st.cache_data(show_spinner=False)
def ask_endpoint(question: str) -> dict:
    r = requests.post(f"{ENDPOINT_URL}/v1/chat/completions",
                      headers={"Authorization": f"Bearer {ENDPOINT_KEY}", "Content-Type": "application/json"},
                      json={"messages": [{"role": "user", "content": question}]}, timeout=90)
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"error": r.text}
    return {"status": r.status_code, "latency": r.elapsed.total_seconds(), "data": data}


@st.cache_data(show_spinner=False)
def cached_examples() -> dict:
    """id -> (question, raw record) for the answers collected during the evaluation."""
    out = {}
    for f in sorted(RAW_ANSWERS.glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        q = rec["request"]["messages"][-1]["content"]
        out[f"{f.stem} · {q[:90]}"] = {"status": rec["status"], "latency": rec["latency_s"], "data": rec["response"]}
    return out


def show_answer(res: dict, where: str = "live"):
    data = res["data"]
    with st.container(key=f"card-answer-{where}"):
        if res["status"] != 200 or "choices" not in data:
            st.error(f"HTTP {res['status']}: {data}")
            return
        st.markdown("#### Answer")
        st.write(data["choices"][0]["message"]["content"])
        ctx = data.get("contexts", [])
        st.markdown(f"<span class='meta'>⏱ {res['latency']:.2f} s · {len(ctx)} chunks retrieved</span>",
                    unsafe_allow_html=True)
        if ctx:
            chips = "".join(
                f"<span class='chip' style='animation-delay:{i*0.08:.2f}s'>📄 {c.get('source','')} · p.{c.get('page','?')} · {c.get('score',0):.2f}</span>"
                for i, c in enumerate(ctx))
            st.markdown(chips, unsafe_allow_html=True)
            with st.expander("Show retrieved chunks"):
                for c in ctx:
                    st.markdown(f"**{c.get('source','')}** (p. {c.get('page','?')}, score {c.get('score',0):.3f})")
                    st.caption(c.get("text", "")[:1200])


# ------------------------------------------------------------------ page: Demo
if st.session_state.page == "Demo":
    st.markdown("<h1 class='hero'>Ask the papers</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub'>183 AI engineering papers · one question at a time</p>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2.2, 1])
    with mid:
        live, examples = st.tabs(["✨ Ask live", "🗂 Cached test-set answers (no API call)"])
        with live:
            q = st.text_input("Question", placeholder="e.g. What is WOLF?", label_visibility="collapsed")
            if wide_button("Ask", key="ask") and q.strip():
                if not (ENDPOINT_URL and ENDPOINT_KEY):
                    st.warning("ENDPOINT_URL / ENDPOINT_KEY are not set in .env – use the cached answers tab.")
                else:
                    with st.spinner("Retrieving and generating…"):
                        try:
                            show_answer(ask_endpoint(q.strip()), "live")
                        except Exception as e:  # network errors etc.
                            st.error(str(e))
        with examples:
            ex = cached_examples()
            if not ex:
                st.info("No cached answers found in raw/answers/.")
            else:
                choice = st.selectbox("Test-set question", list(ex.keys()), label_visibility="collapsed")
                show_answer(ex[choice], "cached")
    st.markdown(f"<p style='text-align:center;margin-top:36px'><a class='gh' href='{REPO_URL}' target='_blank'>View code & data on GitHub →</a></p>",
                unsafe_allow_html=True)

# ------------------------------------------------------------------ page: Results (animated dashboard)
elif st.session_state.page == "Results":
    st.markdown("<h1 class='hero'>The results</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub'>58 test questions · 183 documents · ≈290 endpoint requests</p>", unsafe_allow_html=True)
    rows = "".join(
        f"""<div class="row"><div class="lab">{t} <span>n={n}</span></div>""" +
        "".join(f"""<div class="bar"><i style="--w:{v*100:.0f}%;--d:{(ri*5+mi)*0.06:.2f}s;--c:{c}"></i><b>{v:.2f}</b></div>"""
                for mi, (v, c) in enumerate(zip(vals, ["#DA7B93", "#5FA6A7", "#F0B3C2", "#3F8586", "#B5556F"]))) + "</div>"
        for ri, (t, n, *vals) in enumerate(RAGAS))
    components.html(f"""
<html><head><style>
@import url('https://fonts.googleapis.com/css2?family=Lilita+One&family=Barlow+Condensed:wght@500;600&family=Inter:wght@400;600&display=swap');
body {{ margin:0; font-family: Inter, system-ui, sans-serif; color:#F4ECEE; background:transparent; }}
.kpis {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:16px; }}
.kpi {{ background:rgba(28,51,52,.8); border:1px solid rgba(218,123,147,.28); border-radius:26px; padding:20px;
        text-align:center; animation: up .7s cubic-bezier(.2,.8,.2,1) both; }}
.kpi:nth-child(2){{animation-delay:.1s}} .kpi:nth-child(3){{animation-delay:.2s}} .kpi:nth-child(4){{animation-delay:.3s}}
.kpi .v {{ font-family:'Lilita One', cursive; font-size:2.7rem; color:#fff; }}
.kpi .l {{ color:#DA7B93; font-family:'Barlow Condensed', sans-serif; text-transform:uppercase; letter-spacing:.14em; font-size:.85rem; margin-top:4px; }}
@keyframes up {{ from{{opacity:0; transform:translateY(24px)}} to{{opacity:1; transform:none}} }}
.panel {{ margin-top:22px; background:rgba(28,51,52,.8); border:1px solid rgba(218,123,147,.28); border-radius:26px; padding:20px 22px; }}
h3 {{ margin:0 0 12px; color:#fff; font-family:'Lilita One', cursive; font-weight:400; font-size:1.3rem; letter-spacing:.02em; }}
.head, .row {{ display:grid; grid-template-columns: 1.4fr repeat(5, 1fr); gap:10px; align-items:center; }}
.head div {{ color:#DA7B93; font-family:'Barlow Condensed', sans-serif; font-size:.75rem; text-transform:uppercase; letter-spacing:.06em; }}
.row {{ padding:7px 0; border-top:1px solid rgba(255,255,255,.05); }}
.lab {{ font-weight:600; font-size:.9rem; }} .lab span {{ color:#9fb9ba; font-weight:400; font-size:.75rem; }}
.bar {{ position:relative; height:22px; background:rgba(244,236,238,.08); border-radius:999px; overflow:hidden; }}
.bar i {{ position:absolute; inset:0 auto 0 0; width:0; background:var(--c); border-radius:999px;
          animation: grow 1.2s cubic-bezier(.2,.8,.2,1) forwards; animation-delay:var(--d); opacity:.85; }}
@keyframes grow {{ to {{ width:var(--w); }} }}
.bar b {{ position:relative; font-size:.75rem; padding-left:8px; line-height:22px; }}
.grid2 {{ display:grid; grid-template-columns: 1fr 1fr; gap:16px; margin-top:22px; }}
.ring {{ display:flex; align-items:center; gap:18px; }}
circle.fg {{ stroke-dasharray: 314; stroke-dashoffset: 314; animation: ring 1.6s .3s cubic-bezier(.2,.8,.2,1) forwards; }}
@keyframes ring {{ to {{ stroke-dashoffset: calc(314 - 314 * var(--p)); }} }}
ul {{ margin:6px 0 0; padding-left:18px; color:#e9dfe2; font-size:.88rem; line-height:1.55; }}
</style></head><body>
<div class="kpis">
  <div class="kpi"><div class="v" data-to="177" data-suffix="/183">0</div><div class="l">documents found by title</div></div>
  <div class="kpi"><div class="v" data-to="0.81" data-dec="2">0</div><div class="l">faithfulness (answered questions)</div></div>
  <div class="kpi"><div class="v" data-to="0.60" data-dec="2">0</div><div class="l">context recall (all 47)</div></div>
  <div class="kpi"><div class="v" data-to="1.06" data-dec="2" data-suffix=" s">0</div><div class="l">median chat latency</div></div>
</div>
<div class="panel"><h3>Ragas scores by question type (judge: GPT-OSS 120B)</h3>
  <div class="head"><div>type</div><div>faithfulness</div><div>relevancy</div><div>ctx precision</div><div>ctx recall</div><div>factual corr.</div></div>
  {rows}
</div>
<div class="grid2">
  <div class="panel ring">
    <svg width="120" height="120" viewBox="0 0 120 120">
      <circle cx="60" cy="60" r="50" fill="none" stroke="rgba(244,236,238,.1)" stroke-width="12"/>
      <circle class="fg" cx="60" cy="60" r="50" fill="none" stroke="url(#g)" stroke-width="12" stroke-linecap="round"
              transform="rotate(-90 60 60)" style="--p:0.81"/>
      <defs><linearGradient id="g"><stop offset="0" stop-color="#5FA6A7"/><stop offset="1" stop-color="#DA7B93"/></linearGradient></defs>
      <text x="60" y="66" text-anchor="middle" fill="#fff" font-size="22" font-family="Lilita One">34/42</text>
    </svg>
    <div><h3>Answers when it should</h3><ul><li>8 “I don't know” although the right paper was retrieved</li>
    <li>14/16 correct refusals (not indexed, out of scope, unanswerable)</li></ul></div>
  </div>
  <div class="panel"><h3>Coverage of the collection</h3><ul>
    <li>5 papers not indexed (#72, #82, #106, #114, #122)</li>
    <li>1 file with wrong content (#12)</li>
    <li>3 papers indexed twice (ReAct, HyDE, Agent Harness)</li>
    <li>Latency: context 0.61 s, chat 1.06 s (median)</li></ul></div>
</div>
<script>
document.querySelectorAll('[data-to]').forEach(el => {{
  const to = parseFloat(el.dataset.to), dec = parseInt(el.dataset.dec || 0), suf = el.dataset.suffix || '';
  const t0 = performance.now(), dur = 1400;
  const step = now => {{ const k = Math.min((now - t0) / dur, 1), e = 1 - Math.pow(1 - k, 3);
    el.textContent = (to * e).toFixed(dec) + suf; if (k < 1) requestAnimationFrame(step); }};
  requestAnimationFrame(step);
}});
</script></body></html>""", height=720, scrolling=False)

# ------------------------------------------------------------------ page: Report (same text as the report)
else:
    st.markdown("<h1 class='hero'>The report</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub'>LiteratureExplorer RAG endpoint · XYZ Inc. · Leili Motahari</p>", unsafe_allow_html=True)
    pdfs = sorted(Path("report").glob("*.pdf"))
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        if pdfs:
            st.download_button("⬇ Download report (PDF)", pdfs[0].read_bytes(), file_name=pdfs[0].name,
                               mime="application/pdf")
        with st.container(key="card-report"):
            st.markdown(Path("report/report.md").read_text(encoding="utf-8")
                        if Path("report/report.md").exists() else "_report/report.md not found_")