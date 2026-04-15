import streamlit as st
import time
import threading
from agents import build_search_agent, build_scrape_agent, writer_chain, critic_chain

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchFlow AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(160deg, #1a1d2e 0%, #0f1117 100%);
        border-right: 1px solid #2a2d3e;
    }

    /* Title */
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6c63ff, #48cae4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #8888aa;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    /* Stage cards */
    .stage-card {
        background: #1a1d2e;
        border: 1px solid #2a2d3e;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        transition: border-color 0.3s;
    }
    .stage-card.active  { border-color: #6c63ff; }
    .stage-card.done    { border-color: #2ecc71; }
    .stage-card.waiting { border-color: #2a2d3e; opacity: 0.5; }

    .stage-header {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-weight: 600;
        font-size: 0.95rem;
        color: #c8c8e8;
    }
    .stage-body {
        margin-top: 0.5rem;
        font-size: 0.82rem;
        color: #8888aa;
        max-height: 120px;
        overflow-y: auto;
        white-space: pre-wrap;
        word-break: break-word;
    }

    /* Score badge */
    .score-badge {
        display: inline-block;
        padding: 0.25rem 0.9rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        background: linear-gradient(90deg, #6c63ff, #48cae4);
        color: white;
        margin-bottom: 0.5rem;
    }

    /* Report box */
    .report-box {
        background: #1a1d2e;
        border: 1px solid #2a2d3e;
        border-radius: 12px;
        padding: 1.4rem;
        font-size: 0.9rem;
        line-height: 1.7;
        color: #dcdcf0;
        white-space: pre-wrap;
    }

    /* Run button */
    div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #6c63ff, #48cae4);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1rem;
        padding: 0.55rem 2rem;
        width: 100%;
        transition: opacity 0.2s;
    }
    div[data-testid="stButton"] > button:hover { opacity: 0.85; }

    /* Divider */
    hr { border-color: #2a2d3e; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { background: #1a1d2e; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #8888aa; }
    .stTabs [aria-selected="true"] { color: #6c63ff !important; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ────────────────────────────────────────────────────────────────────
def extract_score(critic_text: str) -> str:
    """Pull 'score: X / 10' from critic output."""
    import re
    m = re.search(r"score\s*[:\-]\s*(\d+(?:\.\d+)?)\s*/\s*10", critic_text, re.IGNORECASE)
    return f"{m.group(1)} / 10" if m else "N/A"


def run_pipeline(topic: str, status: dict):
    """Run the full pipeline, writing results into `status` dict (shared with UI)."""
    try:
        # ── Stage 1: Search ──────────────────────────────────────────────────
        status["stage"] = "search"
        search_agent = build_search_agent()
        search_result = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
        })
        status["search_results"] = search_result["messages"][-1].content
        time.sleep(2)

        # ── Stage 2: Scrape ──────────────────────────────────────────────────
        status["stage"] = "scrape"
        reader_agent = build_scrape_agent()
        scrape_query = (
            f"I have these search results about '{topic}':\n{status['search_results'][:1000]}\n"
            "Identify the single best URL from these results and use the 'web_scrape' tool on it now. "
            "Do not suggest URLs; you must actually scrape one."
        )
        reader_result = reader_agent.invoke({"messages": [("user", scrape_query)]})
        status["scraped_content"] = reader_result["messages"][-1].content
        time.sleep(2)

        # ── Stage 3: Write ───────────────────────────────────────────────────
        status["stage"] = "write"
        research_combined = (
            f"search results:\n{status['search_results']}\n\n"
            f"scraped content:\n{status['scraped_content']}\n\n"
        )
        status["writer_result"] = writer_chain.invoke({
            "topic": topic,
            "research": research_combined
        })

        # ── Stage 4: Critique ────────────────────────────────────────────────
        status["stage"] = "critique"
        status["critic_result"] = critic_chain.invoke({
            "report": status["writer_result"]
        })

        status["stage"] = "done"

    except Exception as e:
        status["error"] = str(e)
        status["stage"] = "error"


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 ResearchFlow AI")
    st.markdown("---")
    st.markdown("""
**How it works**

1. 🔍 **Search Agent** — queries the web via Tavily  
2. 🕷️ **Scrape Agent** — deep-reads the best source  
3. ✍️ **Writer Chain** — synthesises a structured report  
4. 🧠 **Critic Chain** — scores & critiques the report  
""")
    st.markdown("---")
    st.markdown("**Model:** `llama-3.3-70b-versatile`")
    st.markdown("**Backend:** LangGraph · LangChain · Groq")
    st.caption("Rate-limited to 1 req/10 s to stay within free tier.")


# ─── Main ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🔬 ResearchFlow AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Multi-agent research pipeline · Search → Scrape → Write → Critique</div>', unsafe_allow_html=True)

topic = st.text_input(
    "Research Topic",
    placeholder="e.g. Latest breakthroughs in quantum computing 2024",
    label_visibility="collapsed",
)

run_btn = st.button("🚀 Run Research Pipeline", disabled=not bool(topic and topic.strip()))

# ─── Session state init ───────────────────────────────────────────────────────
if "pipeline_status" not in st.session_state:
    st.session_state.pipeline_status = None
if "running" not in st.session_state:
    st.session_state.running = False

# ─── Kick off pipeline in background thread ───────────────────────────────────
if run_btn and topic.strip():
    st.session_state.pipeline_status = {"stage": "init"}
    st.session_state.running = True

    t = threading.Thread(
        target=run_pipeline,
        args=(topic.strip(), st.session_state.pipeline_status),
        daemon=True,
    )
    t.start()

# ─── Live Progress Display ────────────────────────────────────────────────────
if st.session_state.running and st.session_state.pipeline_status is not None:
    status = st.session_state.pipeline_status
    stage = status.get("stage", "init")

    STAGES = [
        ("search",   "🔍", "Search Agent",   "Querying Tavily for reliable sources…"),
        ("scrape",   "🕷️", "Scrape Agent",   "Extracting deep content from best URL…"),
        ("write",    "✍️", "Writer Chain",   "Synthesising structured research report…"),
        ("critique", "🧠", "Critic Chain",   "Scoring and critiquing the report…"),
    ]

    STAGE_ORDER = [s[0] for s in STAGES]
    current_idx = STAGE_ORDER.index(stage) if stage in STAGE_ORDER else (4 if stage == "done" else -1)

    st.markdown("### ⚙️ Pipeline Progress")

    for i, (key, icon, label, desc) in enumerate(STAGES):
        if i < current_idx or stage == "done":
            css = "done";   indicator = "✅"
        elif i == current_idx:
            css = "active"; indicator = "⏳"
        else:
            css = "waiting"; indicator = "🔘"

        st.markdown(f"""
        <div class="stage-card {css}">
            <div class="stage-header">{indicator} {icon} {label}</div>
            <div class="stage-body">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Error ────────────────────────────────────────────────────────────────
    if stage == "error":
        st.error(f"❌ Pipeline failed: {status.get('error', 'Unknown error')}")
        st.session_state.running = False

    # ── Still running → auto-rerun ────────────────────────────────────────────
    elif stage != "done":
        time.sleep(3)
        st.rerun()

    # ── Done: render results ──────────────────────────────────────────────────
    else:
        st.session_state.running = False
        st.success("✅ Pipeline complete!")
        st.markdown("---")

        tab1, tab2, tab3, tab4 = st.tabs(["📄 Report", "🧠 Critique", "🔍 Search Results", "🕷️ Scraped Content"])

        with tab1:
            st.markdown("### 📄 Research Report")
            st.markdown(f'<div class="report-box">{status.get("writer_result","")}</div>', unsafe_allow_html=True)
            st.download_button(
                "⬇️ Download Report (.txt)",
                data=status.get("writer_result", ""),
                file_name=f"report_{topic[:30].replace(' ','_')}.txt",
                mime="text/plain",
            )

        with tab2:
            st.markdown("### 🧠 Critic Evaluation")
            score = extract_score(status.get("critic_result", ""))
            st.markdown(f'<div class="score-badge">Score: {score}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="report-box">{status.get("critic_result","")}</div>', unsafe_allow_html=True)

        with tab3:
            st.markdown("### 🔍 Raw Search Results")
            st.text_area("", value=status.get("search_results", ""), height=300, label_visibility="collapsed")

        with tab4:
            st.markdown("### 🕷️ Scraped Web Content")
            st.text_area("", value=status.get("scraped_content", ""), height=300, label_visibility="collapsed")