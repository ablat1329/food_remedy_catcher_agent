import streamlit as st
import re
import json
from typing import Dict, List
from openai import OpenAI

from food_remedy_tools import (
    load_vectordb,
    get_remedy,
    list_remedies,
    find_by_ingredient
)

# ========== LLM CONFIG ==========
client = OpenAI()
MAX_TOKENS = 300  # safe token limit for short reasoning

# ========== SHORT MEMORY ==========
def get_recent_context(n: int = 3) -> str:
    """Return last n conversation rounds (user + assistant)."""
    msgs = st.session_state.chat_history[-(n * 2):]
    context_lines = []
    for msg in msgs:
        if msg["role"] == "user":
            context_lines.append(f"Parent: {msg['text']}")
        elif msg["role"] == "assistant" and "text" in msg:
            context_lines.append(f"Assistant: {msg['text']}")
    return "\n".join(context_lines).strip()

# ========== LLM HELPERS ==========
def rewrite_query_llm(user_input: str) -> str:
    """Rewrite vague or long parent input into a concise symptom query."""
    try:
        context = get_recent_context()
        prompt = (
            f"You are a pediatric home remedy assistant. Based on this conversation and the latest message, "
            f"rewrite it as a short, clear search query describing the child's symptom or condition.\n\n"
            f"Conversation:\n{context}\n\nMessage: {user_input}\n\nRewritten query:"
        )
        resp = client.responses.create(model="gpt-4o-mini", input=prompt, max_output_tokens=MAX_TOKENS)
        
        
        return resp.output_text.strip()
    except Exception as e:
        st.warning(f"⚠️ Query rewrite failed, using original input. ({e})")
        return user_input

def classify_intent_llm(user_input: str) -> str:
    """Return 'symptom', 'ingredient', or 'category'."""
    try:
        context = get_recent_context()
        prompt = (
            f"Given the conversation below, classify the parent's latest message as one of: "
            f"'symptom', 'ingredient', or 'category'.\n\n"
            f"Conversation:\n{context}\n\nMessage: {user_input}\n\nAnswer with one word only."
        )
        resp = client.responses.create(model="gpt-4o-mini", input=prompt, max_output_tokens=5)
        return resp.output_text.strip().lower()
    except Exception as e:
        st.warning(f"⚠️ Intent classification failed, fallback to keywords. ({e})")
        low = user_input.lower()
        if any(p in low for p in ["with", "using", "i have", "have"]):
            return "ingredient"
        if any(p in low for p in ["category", "type", "skin", "digestive", "respiratory", "fever"]):
            return "category"
        return "symptom"

def wants_single_remedy_llm(user_input: str) -> bool:
    """Use LLM (with recent conversation) to infer if user wants a single or multiple remedies."""
    try:
        context = get_recent_context()
        prompt = (
            f"You are a pediatric home remedy assistant.\n"
            f"Using the conversation history and this new message, decide if the parent wants "
            f"a **single best remedy** or **multiple remedy options**.\n\n"
            f"Conversation:\n{context}\n\nMessage: {user_input}\n\n"
            f"Answer strictly with one word: 'single' or 'multiple'."
        )
        resp = client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            max_output_tokens=10
        )
        ans = resp.output_text.strip().lower()
        if "single" in ans:
            return True
        if "multiple" in ans:
            return False
    except Exception as e:
        st.warning(f"⚠️ Single/multiple detection failed, fallback to heuristic. ({e})")
        low = user_input.lower()
        if any(p in low for p in ["one remedy", "just one", "best remedy", "single remedy", "recommend one"]):
            return True
    return False

# ========== PAGE CONFIG ==========
st.set_page_config(page_title="Child Home Remedies Assistant", page_icon="🧸", layout="wide")

st.title("🧸 Child Home Remedies Assistant")
st.markdown("""
**Natural, safe home remedies for common childhood ailments** — backed by research and traditional wisdom.

⚠️ These remedies are complementary, **not medical advice**.  
Always consult a pediatrician for infants under 6 months or for severe or persistent symptoms.
""")

# ========== HELPERS ==========
def extract_age_in_months(text: str) -> int:
    text_lower = text.lower()
    for pattern in [r"(\d+)\s*(?:year|yr)s?\s*old", r"(\d+)\s*(?:year|yr)s?", r"my\s*(\d+)\s*(?:year|yr)"]:
        if m := re.search(pattern, text_lower):
            return int(m.group(1)) * 12
    for pattern in [r"(\d+)\s*(?:month|mo)s?\s*old", r"(\d+)\s*(?:month|mo)s?"]:
        if m := re.search(pattern, text_lower):
            return int(m.group(1))
    if any(w in text_lower for w in ["infant", "baby", "newborn"]):
        return 6
    if "toddler" in text_lower:
        return 24
    return 36

def render_remedy(remedy: Dict):
    """Pretty, structured rendering of one remedy with numbered steps."""
    st.markdown(f"### 🌿 {remedy.get('title', 'Untitled Remedy')}")
    badges = []
    if remedy.get("contains_honey"): badges.append("🍯 Contains honey")
    if remedy.get("trust_score") == "high": badges.append("✅ High trust")
    if remedy.get("evidence_level") == "research-backed": badges.append("🔬 Research-backed")
    if badges:
        st.caption(" • ".join(badges))
    st.caption(f"👶 Safe for: {remedy.get('age_min_months', 0)}+ months")
    st.markdown("---")

    if remedy.get("description"):
        st.markdown("**What it does:**")
        st.write(remedy["description"])

    if remedy.get("why_it_works"):
        with st.expander("🔬 Why it works", expanded=False):
            st.write(remedy["why_it_works"])

    if remedy.get("ingredients"):
        st.markdown("**🥄 Ingredients:**")
        for ing in remedy["ingredients"]:
            st.markdown(f"- {ing}")

    if remedy.get("steps"):
        st.markdown("**🧾 Preparation Steps:**")
        for i, step in enumerate(remedy["steps"], 1):
            st.markdown(f"{i}. {step}")

    if remedy.get("dosage"):
        st.markdown(f"**💧 Dosage:** {remedy['dosage']}")
    if remedy.get("duration"):
        st.markdown(f"**⏱️ Duration:** {remedy['duration']}")

    warnings = remedy.get("warnings", []) + remedy.get("contraindications", [])
    if warnings:
        st.markdown("**⚠️ Safety Information:**")
        for w in warnings:
            st.warning(w)

    if remedy.get("source_url"):
        st.caption(f"📚 Source: [{remedy['source_url']}]({remedy['source_url']})")
    st.markdown("---")

# ========== SESSION STATE ==========
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "kb_loaded" not in st.session_state:
    with st.spinner("🔄 Loading remedy database..."):
        try:
            load_vectordb()
            st.session_state.kb_loaded = True
            st.success("✅ Knowledge base ready!")
        except Exception as e:
            st.error(f"❌ Failed to load FAISS database: {e}")
            st.session_state.kb_loaded = False

# ========== SIDEBAR ==========
with st.sidebar:
    st.title("⚙️ Settings")

    st.subheader("Child's Age")
    age_mode = st.radio("Input method:", ["Extract from message", "Manual input"], index=0)
    if age_mode == "Manual input":
        age_years = st.slider("Age (years)", 0, 18, 3)
        age_months_manual = age_years * 12
        st.caption(f"= {age_months_manual} months")
    else:
        age_months_manual = None

    st.markdown("---")
    st.subheader("Search Settings")
    max_results = st.slider("Max results", 1, 10, 5)

    st.markdown("---")
    st.subheader("🔍 Quick Searches")
    if st.button("🫁 Respiratory (cough, cold)"):
        st.session_state.quick_search = "respiratory remedies"
    if st.button("🍽️ Digestive (stomach)"):
        st.session_state.quick_search = "digestive stomach remedies"
    if st.button("🌡️ Fever"):
        st.session_state.quick_search = "fever remedies"
    if st.button("🧴 Skin (rash, acne)"):
        st.session_state.quick_search = "skin remedies"

    st.markdown("---")
    st.subheader("💾 Actions")
    if st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        st.rerun()
    if st.button("📥 Export chat"):
        chat_json = json.dumps(st.session_state.chat_history, indent=2)
        st.download_button("Download JSON", data=chat_json, file_name="chat_history.json", mime="application/json")

# ========== CHAT DISPLAY ==========
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if "remedy" in msg:
            render_remedy(msg["remedy"])
        elif "remedies" in msg:
            st.markdown(msg.get("text", ""))
            for i, r in enumerate(msg["remedies"]):
                with st.expander(f"🌿 {r['title']}", expanded=(i == 0)):
                    render_remedy(r)
        else:
            st.markdown(msg["text"])

# ========== USER INPUT ==========
user_input = st.chat_input("Describe your child's symptom...")

# Handle quick search
if "quick_search" in st.session_state:
    user_input = st.session_state.quick_search
    del st.session_state.quick_search

if user_input:
    user_input = user_input.strip()
    if len(user_input) < 3:
        st.warning("⚠️ Please describe the symptom in more detail.")
        st.stop()
    if not st.session_state.kb_loaded:
        st.error("❌ Knowledge base not loaded. Please refresh.")
        st.stop()

    st.session_state.chat_history.append({"role": "user", "text": user_input})

    age_months = age_months_manual if age_mode == "Manual input" else extract_age_in_months(user_input)

    with st.spinner("🤖 Understanding your question..."):
        intent = classify_intent_llm(user_input)
        rewritten_query = rewrite_query_llm(user_input)
        wants_one = wants_single_remedy_llm(user_input)

    with st.spinner("🔍 Searching remedies..."):
        if intent == "ingredient":
            ingredient_match = re.search(r'(?:i have|using|with)\s+(\w+)', user_input.lower())
            ingredient = ingredient_match.group(1) if ingredient_match else rewritten_query
            remedies = find_by_ingredient(ingredient, age_months, k=max_results)
            if remedies:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "text": f"Found {len(remedies)} remedies using **{ingredient}**:",
                    "remedies": remedies
                })
            else:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "text": f"No remedies found using {ingredient}."
                })

        elif wants_one:
            remedy = get_remedy(rewritten_query, age_months)
            if "error" in remedy:
                st.session_state.chat_history.append({"role": "assistant", "text": remedy["error"]})
            else:
                st.session_state.chat_history.append({"role": "assistant", "remedy": remedy})

        else:
            remedies = list_remedies(rewritten_query, age_months, k=max_results)
            if remedies and "error" not in remedies[0]:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "text": f"Here are remedies for **'{rewritten_query}'** ({age_months} months old):",
                    "remedies": remedies
                })
            else:
                err = remedies[0].get("error", "No remedies found.") if remedies else "No remedies found."
                st.session_state.chat_history.append({"role": "assistant", "text": err})

    # keep only last 3 rounds (6 messages)
    st.session_state.chat_history = st.session_state.chat_history[-6:]
    st.rerun()
