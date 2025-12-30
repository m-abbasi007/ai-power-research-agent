import streamlit as st
from groq import Groq
import os
import re
import wikipedia
import arxiv
import math
import datetime
from duckduckgo_search import DDGS

# =========================================================
# PAGE CONFIG – PROFESSIONAL UI
# =========================================================
st.set_page_config(
    page_title="AI Power Research Agent",
    page_icon="🧠",
    layout="wide"
)

# =========================================================
# HEADER
# =========================================================
st.markdown("""
<h1 style='text-align:center;'>🧠 AI Power Research Agent</h1>
<p style='text-align:center; font-size:18px;'>
Accurate • Tool-Verified • Instructor-Grade Agent
</p>
<hr>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR CONTROLS
# =========================================================
st.sidebar.header("⚙️ Agent Controls")

api_key = st.sidebar.text_input("GROQ API KEY", type="password") or os.getenv("GROQ_API_KEY")

model_choice = st.sidebar.selectbox(
    "Model",
    [
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
        "llama-3.1-8b-instant"
    ]
)

max_steps = st.sidebar.slider("Reasoning Steps", 2, 8, 5)

answer_mode = st.sidebar.radio(
    "Answer Mode",
    ["Concise Answer Only", "Full Reasoning (Thought + Observation)"]
)

st.sidebar.markdown("""
---
**Best for factual accuracy:**  
✔ Qwen 3-32B  
✔ WebSearch enforced
""")

# =========================================================
# TOOL FUNCTIONS (25 TOOLS)
# =========================================================
def web_search(q): 
    with DDGS() as d: 
        return "\n".join(r["title"] + " - " + r["href"] for r in d.text(q, max_results=8))

def wiki_summary(q): 
    return wikipedia.summary(q, sentences=3)

def wiki_page(q): 
    return wikipedia.page(q).title

def wiki_search(q): 
    return wikipedia.search(q, results=10)

def arxiv_summary(q): 
    return next(arxiv.Search(query=q).results()).summary[:500]

def arxiv_link(q): 
    return next(arxiv.Search(query=q).results()).entry_id

def arxiv_authors(q):
    return ", ".join(next(arxiv.Search(query=q).results()).authors)

def calc(expr): 
    return str(eval(expr, {"__builtins__": {}}, math.__dict__))

def today(): 
    return str(datetime.date.today())

def current_year(): 
    return str(datetime.date.today().year)

def word_count(t): 
    return str(len(t.split()))

def char_count(t): 
    return str(len(t))

def uppercase(t): 
    return t.upper()

def lowercase(t): 
    return t.lower()

def titlecase(t): 
    return t.title()

def is_list_request(q): 
    return "yes" if any(x in q.lower() for x in ["list", "all", "since", "complete"]) else "no"

def force_enumeration(_: str):
    return "Enumeration enforced: NO summarization allowed."

def fact_check(q):
    return web_search("fact check " + q)

def timeline(q):
    return web_search("timeline of " + q)

def who_is(q):
    return web_search("who is " + q)

def when(q):
    return web_search("when did " + q)

# =========================================================
# TOOL REGISTRY (25)
# =========================================================
TOOLS = {
    "WebSearch": web_search,
    "WikipediaSummary": wiki_summary,
    "WikipediaPage": wiki_page,
    "WikipediaSearch": wiki_search,
    "ArxivSummary": arxiv_summary,
    "ArxivLink": arxiv_link,
    "ArxivAuthors": arxiv_authors,
    "Calculator": calc,
    "Today": today,
    "CurrentYear": current_year,
    "WordCount": word_count,
    "CharCount": char_count,
    "Uppercase": uppercase,
    "Lowercase": lowercase,
    "TitleCase": titlecase,
    "IsListRequest": is_list_request,
    "ForceEnumeration": force_enumeration,
    "FactCheck": fact_check,
    "Timeline": timeline,
    "WhoIs": who_is,
    "When": when
}

# =========================================================
# SYSTEM PROMPT (STRICT + FIXES YOUR ISSUE)
# =========================================================
SYSTEM_PROMPT = """
You are a professional research agent.

CRITICAL RULES:
- If the question asks for a LIST, ALL, SINCE, COMPLETE:
  → You MUST enumerate every item.
  → You are FORBIDDEN from summarizing.
- For current events or leaders → MUST use WebSearch.
- NEVER stop early.
- NEVER repeat yourself.

TOOLS AVAILABLE:
""" + ", ".join(TOOLS.keys()) + """

FORMAT STRICTLY:

Thought:
Action:
Action Input:
Observation:

Repeat.

End with:
Final Answer:
"""

ACTION_RE = re.compile(r"^Action:\s*(\w+)", re.I)
INPUT_RE = re.compile(r"^Action Input:\s*(.*)", re.I)

# =========================================================
# AGENT
# =========================================================
def agent(client, question):
    transcript = f"User Question: {question}"
    observation = ""

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=model_choice,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": transcript + "\nObservation:" + observation},
            ],
            temperature=0.1,
            max_tokens=1200
        )

        text = response.choices[0].message.content

        if answer_mode == "Full Reasoning (Thought + Observation)":
            with st.expander(f"🧠 Step {step+1}", expanded=True):
                st.markdown(text)

        if "Final Answer:" in text:
            return text.split("Final Answer:", 1)[1].strip()

        action, action_input = None, None
        for line in text.splitlines():
            if ACTION_RE.match(line):
                action = ACTION_RE.match(line).group(1)
            if INPUT_RE.match(line):
                action_input = INPUT_RE.match(line).group(1)

        if action in TOOLS:
            observation = TOOLS[action](action_input)
            transcript += "\n" + text

    return "Stopped: Max steps reached."

# =========================================================
# CHAT
# =========================================================
query = st.chat_input("Ask a factual or research question…")

if query:
    st.chat_message("user").write(query)

    if not api_key:
        st.error("Please enter GROQ API key")
    else:
        client = Groq(api_key=api_key)
        with st.spinner("🔍 Researching with tools..."):
            answer = agent(client, query)
        st.chat_message("assistant").write(answer)
