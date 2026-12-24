import html
from datetime import date, datetime, timedelta

import streamlit as st
from dotenv import load_dotenv
import history
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:#06060b;--glass:rgba(18,18,28,.65);--line:rgba(255,255,255,.08);--v1:#7c3aed;--v2:#a855f7;
--c1:#06b6d4;--c2:#22d3ee;--ok:#10b981;--amber:#f59e0b;--text:#ececf6;--muted:#9a9ab8;}

/* chrome: keep header so the sidebar toggle still works */
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stToolbarActions"],.stAppDeployButton{display:none!important}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.5rem!important;max-width:1200px}

/* base and ambient background */
.stApp{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif}
.stApp p,.stApp li,.stApp label,.stApp input{font-family:'Inter',sans-serif}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;color:var(--text)!important}
.stApp::before{content:'';position:fixed;inset:-20%;pointer-events:none;
background:radial-gradient(circle at 20% 25%,rgba(124,58,237,.22),transparent 35%),
radial-gradient(circle at 80% 20%,rgba(6,182,212,.15),transparent 32%),
radial-gradient(circle at 60% 85%,rgba(168,85,247,.13),transparent 35%);
animation:aurora 18s ease-in-out infinite alternate}
.stApp::after{content:'';position:fixed;inset:0;pointer-events:none;
background-image:linear-gradient(rgba(255,255,255,.022) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.022) 1px,transparent 1px);
background-size:44px 44px}
[data-testid="stMain"]{position:relative;z-index:1}
[data-testid="stSidebar"]{background:rgba(10,10,18,.94);border-right:1px solid var(--line)}

/* sidebar */
.label{font:500 .7rem 'JetBrains Mono',monospace;letter-spacing:.12em;color:var(--muted);margin:.8rem 0 .2rem}
[class*="st-key-open_"] button{border-radius:12px;justify-content:flex-start;text-align:left;min-height:2.8rem}
[class*="st-key-del_"] button{border-radius:12px;padding:.25rem .4rem;min-height:2.8rem}
.stTabs [aria-selected="true"]{color:var(--v2)!important}
.stTabs [data-baseweb="tab-highlight"]{background:var(--v2)!important}
/* hide the "Press Enter to apply" hint that overlaps the sidebar inputs */
[data-testid="stSidebar"] [data-testid="InputInstructions"]{display:none!important}

/* violet focus border instead of red */
[data-testid="stSidebar"] [data-testid="stTextInputRootElement"]:focus-within{
  border-color:var(--v2)!important;
  box-shadow:0 0 0 3px rgba(168,85,247,.2)!important}

/* hero */
.brand{font:700 1.3rem 'Space Grotesk',sans-serif;color:var(--text)}
.sub{color:var(--muted);font-size:.9rem;margin:.2rem 0 1.2rem}
.hero{font:700 clamp(2.2rem,5vw,3.6rem)/1.15 'Space Grotesk',sans-serif;
background:linear-gradient(100deg,#fff,var(--v2),var(--c2),#fff);background-size:300% 100%;
-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:shimmer 8s linear infinite}

/* inputs */
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div{background:#12121c!important;border-color:var(--line)!important;border-radius:10px!important;color:var(--text)!important}
.stApp input{color:var(--text)!important}
[data-baseweb="input"]:focus-within{border-color:var(--v2)!important;box-shadow:0 0 0 3px rgba(168,85,247,.2)}

/* buttons */
.stButton>button,.stFormSubmitButton>button{position:relative;overflow:hidden;border-radius:999px;border:1px solid var(--line);
background:var(--glass);color:var(--text);font-weight:600;transition:transform .15s,box-shadow .25s}
button[kind="primary"],button[kind="primaryFormSubmit"]{background:linear-gradient(120deg,var(--v1),var(--v2))!important;border:0!important;color:#fff!important;box-shadow:0 0 18px rgba(124,58,237,.4)}
.stButton>button:hover,.stFormSubmitButton>button:hover{transform:translateY(-1px);box-shadow:0 0 28px rgba(168,85,247,.55);color:#fff}
.stButton>button:active,.stFormSubmitButton>button:active{transform:scale(.96)}
.stButton>button::after,.stFormSubmitButton>button::after{content:'';position:absolute;top:0;left:-80%;width:50%;height:100%;
background:linear-gradient(100deg,transparent,rgba(255,255,255,.3),transparent);transform:skewX(-20deg);transition:left .5s}
.stButton>button:hover::after,.stFormSubmitButton>button:hover::after{left:130%}

/* stepper */
.track{display:flex;background:var(--glass);border:1px solid var(--line);border-radius:18px;padding:1.3rem .5rem 1rem;margin:.5rem 0 1rem;backdrop-filter:blur(16px)}
.step{flex:1;position:relative;text-align:center;color:var(--muted);font-size:.85rem}
.step:not(:last-child)::after{content:'';position:absolute;top:18px;left:calc(50% + 28px);width:calc(100% - 56px);height:3px;border-radius:3px;background:#26263a}
.step.done:not(:last-child)::after{background:linear-gradient(90deg,var(--ok),var(--c2));box-shadow:0 0 10px var(--ok)}
.dot{width:40px;height:40px;margin:0 auto .55rem;border-radius:50%;border:2px solid #34344a;display:grid;place-items:center;font-size:1.05rem}
.step.active,.step.done{color:var(--text)}
.step.active .dot{border-color:var(--c2);background:rgba(34,211,238,.14);animation:ring 1.4s infinite}
.step.done .dot{border-color:var(--ok);background:var(--ok);color:#04120c;font-weight:700;animation:pop .35s ease-out}

/* live activity panel */
.work{text-align:center;padding:2.5rem 1rem;background:var(--glass);border:1px solid var(--line);border-radius:18px;backdrop-filter:blur(16px);animation:fadeUp .45s ease-out}
.work h3{margin:.8rem 0 .2rem}.work p{color:var(--muted)!important}
.viz{height:90px;display:flex;gap:7px;align-items:center;justify-content:center}
.viz i{display:block;width:9px;height:64px;border-radius:9px;background:linear-gradient(var(--v2),var(--c2));animation:eq 1s ease-in-out infinite}
.viz i:nth-child(2n){animation-delay:.2s}.viz i:nth-child(3n){animation-delay:.45s}
.viz.lines{flex-direction:column;gap:10px}
.viz.lines i{height:9px;width:240px;animation:type 1.8s ease-in-out infinite}
.viz.lines i:nth-child(2n){width:180px;animation-delay:.3s}.viz.lines i:nth-child(3n){width:210px;animation-delay:.6s}
.viz.dots i{width:18px;height:18px;animation:hop 1s ease-in-out infinite}
.viz.dots i:nth-child(2n){animation-delay:.15s}.viz.dots i:nth-child(3n){animation-delay:.3s}
@keyframes eq{0%,100%{transform:scaleY(.25)}50%{transform:scaleY(1)}}
@keyframes type{0%{clip-path:inset(0 100% 0 0)}60%,100%{clip-path:inset(0 0 0 0)}}
@keyframes hop{50%{transform:translateY(-22px);opacity:.5}}

/* glass cards */
.banner,[class*="st-key-card_"],.st-key-chatlog,[data-testid="stExpander"]{background:var(--glass);backdrop-filter:blur(16px);border:1px solid var(--line);border-radius:16px}
[class*="st-key-card_"]{padding:1.1rem 1.3rem;transition:transform .25s,box-shadow .25s,border-color .25s;animation:fadeUp .55s ease-out backwards}
[class*="st-key-card_"]:hover,.banner:hover{transform:translateY(-3px);border-color:rgba(168,85,247,.45);box-shadow:0 10px 34px rgba(124,58,237,.22)}
.st-key-card_summary,.st-key-card_actions{border-top:2px solid var(--v2)!important}
.st-key-card_decisions{border-top:2px solid var(--c2)!important;animation-delay:.12s}
.st-key-card_questions{border-top:2px solid var(--amber)!important;animation-delay:.24s}
.banner{padding:1.4rem 1.6rem;margin:1rem 0;transition:.25s;animation:fadeUp .5s ease-out backwards}
.title{font:700 1.6rem 'Space Grotesk',sans-serif;margin:.6rem 0;overflow-wrap:anywhere}
.badge{display:inline-block;font:500 .75rem 'JetBrains Mono',monospace;padding:.25rem .7rem;border-radius:999px;margin-right:.5rem;border:1px solid var(--line);color:var(--muted)}
.badge.ok{color:var(--ok);border-color:rgba(16,185,129,.4);animation:glow 2s infinite}
.transcript{max-height:420px;overflow-y:auto;font:400 .82rem/1.85 'JetBrains Mono',monospace;color:var(--muted);overflow-wrap:anywhere}

/* chat */
.st-key-chatlog{padding:1rem}
[class*="st-key-msg_"]{width:fit-content!important;max-width:82%;padding:.75rem 1rem .1rem;border-radius:16px;animation:slideIn .35s ease-out}
[class*="st-key-msg_user"]{margin-left:auto;background:rgba(124,58,237,.22);border:1px solid rgba(168,85,247,.35);border-bottom-right-radius:4px}
[class*="st-key-msg_assistant"]{background:rgba(6,182,212,.1);border:1px solid rgba(34,211,238,.25);border-bottom-left-radius:4px}
[data-testid="stForm"]{border:0;padding:0}

/* empty state */
.empty{text-align:center;padding:3rem 1rem}
.orb{width:110px;height:110px;margin:0 auto 2rem;border-radius:50%;display:grid;place-items:center;font-size:3rem;position:relative;animation:float 4s ease-in-out infinite}
.orb::before,.orb::after{content:'';position:absolute;inset:0;border-radius:50%;border:1px solid var(--v2);animation:ripple 3s infinite}
.orb::after{animation-delay:1.5s;border-color:var(--c2)}
.pill{display:inline-block;margin:.4rem;padding:.6rem 1.2rem;border-radius:999px;background:var(--glass);border:1px solid var(--line);backdrop-filter:blur(16px)}

@keyframes aurora{to{transform:translate(4%,-3%) scale(1.08)}}
@keyframes shimmer{to{background-position:-300% 0}}
@keyframes fadeUp{from{opacity:0;transform:translateY(18px)}}
@keyframes slideIn{from{opacity:0;transform:translateY(10px)}}
@keyframes ring{0%{box-shadow:0 0 0 0 rgba(34,211,238,.6)}100%{box-shadow:0 0 0 9px transparent}}
@keyframes pop{from{transform:scale(.4)}}
@keyframes glow{50%{box-shadow:0 0 12px rgba(16,185,129,.45)}}
@keyframes float{50%{transform:translateY(-9px)}}
@keyframes ripple{from{opacity:.8}to{opacity:0;transform:scale(1.9)}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}

/* bigger thunder on Analyse */
.st-key-analyse [data-testid="stIconEmoji"]{font-size:1.45rem}

/* delete button: soft outline icon that turns red on hover */
[class*="st-key-del_"] button{background:transparent!important;border:1px solid var(--line)!important;color:var(--muted)!important}
[class*="st-key-del_"] [data-testid="stIconMaterial"]{font-size:1.25rem;transition:transform .2s}
[class*="st-key-del_"] button:hover{background:rgba(244,63,94,.14)!important;border-color:#f43f5e!important;color:#fb7185!important;box-shadow:0 0 16px rgba(244,63,94,.35)!important}
[class*="st-key-del_"] button:hover [data-testid="stIconMaterial"]{transform:scale(1.15) rotate(-8deg)}


.st-key-new_session button {
    font-size: 1.10rem !important;
    font-weight: 600 !important;
}
.st-key-new_session button p::first-letter {
    font-size: 1.15rem !important;
}

</style>"""
st.markdown(CSS, unsafe_allow_html=True)

STEPS = ("audio", "transcript", "title", "summary", "extract", "rag")

# What the user sees: (label, icon, pipeline_steps keys it covers)
STAGES = (
    ("Audio", "🔊", ("audio",)),
    ("Transcript", "📝", ("transcript",)),
    ("Insights", "✨", ("title", "summary", "extract")),
    ("Chat ready", "💬", ("rag",)),
)

for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "current_id": None,
    "pipeline_steps": dict.fromkeys(STEPS, "pending"),
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def md_safe(text) -> str:
    """Stop dollar amounts from being rendered as LaTeX."""
    return str(text).replace("$", "\\$")


def esc(text) -> str:
    """Make text safe to place inside a one-line HTML block."""
    return html.escape(str(text)).replace("$", "&#36;").replace("\r", "").replace("\n", "<br>")


# step: (animation class, number of bars, heading, detail)
ACTIVITY = {
    "audio": ("", 9, "Audio is processing", "Fetching your recording and splitting it into chunks."),
    "transcript": ("lines", 4, "Transcribing the speech", "Turning every word into text. This is usually the longest step."),
    "title": ("dots", 3, "Naming your session", "Picking a title from the transcript."),
    "summary": ("lines", 4, "Writing the summary", "Pulling out the main points."),
    "extract": ("dots", 3, "Finding what matters", "Looking for action items, decisions and open questions."),
    "rag": ("dots", 3, "Getting the chat ready", "Indexing the transcript so you can ask questions."),
}


def render_activity(slot, key: str):
    kind, count, heading, detail = ACTIVITY[key]
    slot.markdown(f'<div class="work"><div class="viz {kind}">{"<i></i>" * count}</div>'
                  f'<h3>{heading}…</h3><p>{detail}</p></div>', unsafe_allow_html=True)


def render_stepper(slot):
    steps = st.session_state.pipeline_steps
    values = set(steps.values())
    if values in ({"pending"}, {"done"}, set()):
        slot.empty()
        return
    rows = ""
    for label, icon, keys in STAGES:
        states = [steps.get(k, "pending") for k in keys]
        if all(x == "done" for x in states):
            state, icon = "done", "✓"
        elif any(x != "pending" for x in states):
            state = "active"
        else:
            state = "pending"
        rows += f'<div class="step {state}"><div class="dot">{icon}</div>{label}</div>'
    slot.markdown(f'<div class="track">{rows}</div>', unsafe_allow_html=True)


def card(key: str, heading: str, body, height: int):
    # Native st.markdown inside a keyed container renders Gemini's lists properly
    with st.container(height=height, key=f"card_{key}"):
        st.markdown(f"#### {heading}")
        st.markdown(md_safe(body))


def show_session(session_id=None):
    """Open a saved session, or go back to the start screen when no id is given."""
    loaded = history.load_session(session_id) if session_id else None
    result, chat = loaded if loaded else (None, [])
    st.session_state.result = result
    st.session_state.chat_history = chat
    st.session_state.current_id = session_id if loaded else None
    st.session_state.pipeline_done = bool(loaded)
    st.session_state.pipeline_steps = dict.fromkeys(STEPS, "pending")


def new_analysis():
    show_session()
    st.session_state.source_input = ""  # empty the URL box for the next video


def remove_session(session_id):
    history.delete_session(session_id)
    if st.session_state.current_id == session_id:
        show_session()


def day_label(created: str) -> str:
    day = datetime.fromisoformat(created).date()
    if day == date.today():
        return "TODAY"
    if day == date.today() - timedelta(days=1):
        return "YESTERDAY"
    return day.strftime("%d %b %Y").upper()


def label(text: str):
    st.markdown(f'<div class="label">{text}</div>', unsafe_allow_html=True)


def render_history(slot):
    sessions = history.list_sessions()
    with slot.container():
        label("HISTORY")
        if not sessions:
            st.caption("Your analysed videos will be saved here.")
            return
        query = st.text_input("Search history", placeholder="🔍 Search title or summary",
                              label_visibility="collapsed", key="history_search").strip().lower()
        matches = [x for x in sessions if query in (x["title"] + " " + x["summary"]).lower()]
        if not matches:
            st.caption("No sessions match your search.")
        last_day = None
        for x in matches:
            day = day_label(x["created"])
            if day != last_day:
                label(day)
                last_day = day
            name = x["title"].translate(str.maketrans("", "", "*#[]$`_")).strip().strip('"') or "Untitled"
            short = name if len(name) <= 42 else name[:41] + "…"
            open_col, del_col = st.columns([5, 1], gap="small")
            open_col.button(short, key=f"open_{x['id']}", on_click=show_session, args=(x["id"],),
                            type="primary" if x["id"] == st.session_state.current_id else "secondary",
                            help=f"{name} · {x['language']} · {x['created'][11:16]}", width="stretch")
            del_col.button("", icon=":material/delete:", key=f"del_{x['id']}", on_click=remove_session,
               args=(x["id"],), help="Delete this session", width="stretch")


# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="brand">🎬 AI Video Assistant</div>',
                unsafe_allow_html=True)
    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)  # adjust px as needed
    st.button("＋ New analysis", on_click=new_analysis, width="stretch", key="new_session")
    label("SOURCE")
    source = st.text_input("YouTube URL or file path",placeholder="Paste YouTube URL or local file path…",
    label_visibility="collapsed", key="source_input")
    run_btn = st.button("Analyse", icon="⚡", type="primary", width="stretch", key="analyse")
    history_slot = st.empty()

# ─── Header ─────────────────────────────────────────────────────────────────
st.markdown('<div class="hero">AI Video Assistant</div><div class="sub">Transcribe, summarise and chat with your meetings.</div>',
            unsafe_allow_html=True)


stepper = st.empty()
render_stepper(stepper)
notice = st.empty()
body = st.empty()  # holds the start screen, live activity or results, one at a time


def update_step(key: str, state: str):
    st.session_state.pipeline_steps[key] = state
    render_stepper(stepper)
    if state == "active":
        render_activity(body, key)


# ─── Pipeline ───────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip():
        notice.error("Enter a YouTube URL or a file path in the sidebar.")
    else:
        st.session_state.processing = True
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.current_id = None
        st.session_state.pipeline_steps = dict.fromkeys(STEPS, "pending")
        render_stepper(stepper)
        try:
            update_step("audio", "active")
            chunks = process_input(source.strip())
            update_step("audio", "done")

            update_step("transcript", "active")
            transcript = transcribe_all(chunks)
            update_step("transcript", "done")

            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            action_items = extract_action_items(transcript)
            decisions = extract_key_decisions(transcript)
            questions = extract_questions(transcript)
            update_step("extract", "done")

            update_step("rag", "active")
            rag_chain = build_rag_chain(transcript)
            update_step("rag", "done")

            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
            }
            st.session_state.pipeline_done = True
            try:
                st.session_state.current_id = history.save_session(
                    st.session_state.result,"auto", source.strip())
            except Exception as e:
                notice.warning(f"Results are ready, but they couldn't be saved to history: {e}")
        except Exception as e:
            for k, v in st.session_state.pipeline_steps.items():
                if v == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            render_stepper(stepper)
            notice.error(f"Analysis failed: {e}")
        finally:
            st.session_state.processing = False

# ─── Results ────────────────────────────────────────────────────────────────
render_history(history_slot)

with body.container():
    if st.session_state.result:
        r = st.session_state.result
        words = len(r["transcript"].split())
        clean_title = str(r["title"]).strip().strip('#*"\' ')
        st.markdown(
            f'<div class="banner"><span class="badge ok">● Analysis complete</span>'
            f'<div class="title">{esc(clean_title)}</div>'
            f'<span class="badge">{words:,} words</span>'
            f'<span class="badge">{max(1, round(words / 220))} min read</span></div>',
            unsafe_allow_html=True)

        overview, insights = st.tabs(["Overview", "Insights"])
        with overview:
            card("summary", "Summary", r["summary"], 420)
            with st.expander("Full transcript"):
                st.markdown(f'<div class="transcript">{esc(r["transcript"])}</div>', unsafe_allow_html=True)
        with insights:
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                card("actions", "Action items", r["action_items"], 400)
            with c2:
                card("decisions", "Key decisions", r["key_decisions"], 400)
            with c3:
                card("questions", "Open questions", r["open_questions"], 400)

        st.markdown("### Chat with your meeting")
        with st.container(height=420, key="chatlog"):
            if not st.session_state.chat_history:
                st.caption("Ask anything about the transcript, such as “What were the main decisions?”")
            for i, msg in enumerate(st.session_state.chat_history):
                with st.container(key=f"msg_{msg['role']}_{i}"):
                    st.markdown(md_safe(msg["content"]))

        with st.form("chat_form", clear_on_submit=True, border=False):
            col_in, col_btn = st.columns([6, 1], gap="small", vertical_alignment="bottom")
            with col_in:
                user_input = st.text_input("Your question", placeholder="Ask about this meeting",
                                           label_visibility="collapsed")
            with col_btn:
                send_btn = st.form_submit_button("Send", type="primary", width="stretch")

        if send_btn and user_input.strip():
            try:
                with st.spinner("Thinking…"):
                    if r["rag_chain"] is None:
                        r["rag_chain"] = build_rag_chain(r["transcript"])
                    answer = ask_question(r["rag_chain"], user_input.strip())
            except Exception as e:
                st.error(f"Couldn’t get an answer: {e}. Send your question again.")
            else:
                st.session_state.chat_history.append({"role": "user", "content": user_input.strip()})
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                history.save_chat(st.session_state.current_id, st.session_state.chat_history)
                st.rerun()

        if st.session_state.chat_history and st.button("Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            history.save_chat(st.session_state.current_id, [])
            st.rerun()

    else:
        st.markdown(
            '<div class="empty"><div class="orb">🎬</div><h3>Analyse your first recording</h3>'
            '<p>Paste a YouTube URL or file path in the sidebar, then press Analyse.</p>'
            '<span class="pill">📝 Transcription</span><span class="pill">📋 Summarisation</span>'
            '<span class="pill">💬 RAG Chat</span></div>',
            unsafe_allow_html=True)