import os
import re
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Tuple

import streamlit as st
import google.generativeai as genai

# ----------------------------
# Config
# ----------------------------
st.set_page_config(page_title="TalentScout AI — Hiring Assistant", layout="wide")
GEMINI_MODEL = "models/gemini-2.5-flash"
CONFIRMATION_CONFIDENCE_THRESHOLD = 0.8

# ----------------------------
# Styling
# ----------------------------
st.markdown(
    """
<style>
.section-center { max-width: 980px; margin: 0 auto; padding: 1rem; }
.chat-message { padding: 12px 16px; border-radius: 12px; margin: 12px 0; display:block; max-width: 88%; word-wrap: break-word; box-sizing: border-box; }
.user { background-color: #E9F6FF; border-left: 6px solid #2B9BFF; color: #072A2A; margin-left: auto; text-align: right; }
.assistant { background-color: #F7FFF4; border-left: 6px solid #2E8B57; color: #032A2A; margin-right: auto; text-align: left; }
.meta { font-size:0.78rem; color:#506069; margin-bottom:6px; }
.typing { font-style:italic; color:#666; margin:8px 0; }
.info-box { background:#fff3cd; border-left:5px solid #ffc107; padding:12px; border-radius:8px; }
.success-box { background:#d4edda; border-left:5px solid #28a745; padding:12px; border-radius:8px; }
.metric-card { background:white; padding:10px; border-radius:8px; box-shadow:0 2px 6px rgba(0,0,0,0.06); }
textarea[readonly] { background:transparent; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------
# Utilities
# ----------------------------
EXIT_KEYWORDS = {"exit", "quit", "bye", "goodbye", "stop", "end", "cancel"}
FRUSTRATION_KEYWORDS = {"confused", "don't understand", "dont understand", "what", "why", "stuck", "help", "frustrated", "annoying", "unclear"}

def detect_exit(text: str) -> bool:
    return any(k in (text or "").lower() for k in EXIT_KEYWORDS)

def detect_frustration(text: str) -> bool:
    return any(k in (text or "").lower() for k in FRUSTRATION_KEYWORDS)

def basic_valid_email(email: str) -> bool:
    return re.match(r'^[\w\.-]+@[\w\.-]+\.\w+$', (email or "").strip()) is not None

def basic_valid_phone(phone: str) -> bool:
    cleaned = re.sub(r"[^\d]", "", (phone or ""))
    return len(cleaned) >= 10

def safe_json_parse(text: str) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"(\{[\s\S]*\})", text)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return None
    return None

# ----------------------------
# Session state initialization
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, str]] = []
if "candidate" not in st.session_state:
    st.session_state.candidate: Dict[str, Any] = {}
if "stage" not in st.session_state:
    st.session_state.stage: str = "greeting"
if "language" not in st.session_state:
    st.session_state.language = "English"
if "sentiment_scores" not in st.session_state:
    st.session_state.sentiment_scores: List[float] = []
if "response_times" not in st.session_state:
    st.session_state.response_times: List[float] = []
if "questions_json" not in st.session_state:
    st.session_state.questions_json: Dict[str, Any] = {}
if "quiz_list" not in st.session_state:
    st.session_state.quiz_list: List[Tuple[str, Dict[str, Any]]] = []
if "quiz_index" not in st.session_state:
    st.session_state.quiz_index: int = 0
if "answers" not in st.session_state:
    st.session_state.answers: List[Dict[str, Any]] = []
if "score" not in st.session_state:
    st.session_state.score: float = 0.0
if "pending_correction" not in st.session_state:
    st.session_state.pending_correction: Dict[str, Any] = {}
if "GEMINI_CONFIGURED" not in st.session_state:
    st.session_state.GEMINI_CONFIGURED = False

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.title("⚙️ TalentScout Settings")
    st.markdown("**Note:** GEMINI_API_KEY should be set in the environment. No in-app key is stored.")
    env_key = os.getenv("GEMINI_API_KEY")
    if not env_key:
        st.warning("GEMINI_API_KEY not set — LLM calls will fail until you set it.")
    else:
        st.caption("API key detected (masked).")
        st.text(env_key[:6] + "..." + env_key[-4:])
    st.markdown("---")
    st.subheader("Progress")
    fields = ["name", "email", "phone", "experience", "position", "location", "techstack"]
    collected = sum(1 for f in fields if st.session_state.candidate.get(f))
    st.progress(collected / len(fields))
    st.write(f"{collected}/{len(fields)} fields collected")
    if st.session_state.candidate:
        with st.expander("Collected info (anonymized)"):
            anon = st.session_state.candidate.copy()
            for k in ("name", "email", "phone"):
                if k in anon:
                    anon[k] = "[REDACTED]"
            st.json(anon)
    st.markdown("---")
    st.subheader("Analytics")
    if st.session_state.sentiment_scores:
        avg = sum(st.session_state.sentiment_scores) / len(st.session_state.sentiment_scores)
        mood = "Positive" if avg > 0.3 else "Negative" if avg < -0.3 else "Neutral"
        st.metric("Overall mood", mood)
        st.metric("Messages", len(st.session_state.messages))
    else:
        st.write("No analytics yet.")
    st.markdown("---")
    if st.button("💾 Export anonymized JSON"):
        payload = {
            "candidate": {k: ("[REDACTED]" if k in ("name", "email", "phone") else v) for k, v in st.session_state.candidate.items()},
            "answers": st.session_state.answers,
            "score": st.session_state.score,
            "ts": datetime.now().isoformat()
        }
        st.download_button("Download JSON", data=json.dumps(payload, indent=2), file_name="candidate_export.json", mime="application/json")
    if st.button("🔄 Restart session"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# ----------------------------
# Configure Gemini
# ----------------------------
GKEY = os.getenv("GEMINI_API_KEY")
if GKEY and not st.session_state.GEMINI_CONFIGURED:
    try:
        genai.configure(api_key=GKEY)
        st.session_state.GEMINI_CONFIGURED = True
    except Exception:
        st.session_state.GEMINI_CONFIGURED = False

# ----------------------------
# Gemini call wrapper (typing indicator)
# ----------------------------
def call_gemini(prompt: str, system: str = "", model: str = GEMINI_MODEL, min_show: float = 0.35) -> str:
    placeholder = st.empty()
    placeholder.markdown("<div class='typing'>🤖 TalentScout is typing...</div>", unsafe_allow_html=True)
    start = time.time()
    try:
        gen_model = genai.GenerativeModel(model)
        content = system + "\n\n" + prompt if system else prompt
        response = gen_model.generate_content(content)
        text = getattr(response, "text", str(response))
    except Exception as e:
        text = f"[ERROR] {e}"
    finally:
        elapsed = time.time() - start
        if elapsed < min_show:
            time.sleep(min_show - elapsed)
        placeholder.empty()
    return text

# ----------------------------
# Semantic validator (LLM-assisted)
# ----------------------------
def validate_field_with_llm(field: str, value: str) -> Dict[str, Any]:
    value_str = (value or "").strip()
    if not value_str:
        return {"valid": False, "corrected": None, "reason": "Empty input", "confidence": 0.0}

    field_lower = field.lower()
    # heuristics
    if field_lower == "email":
        if basic_valid_email(value_str):
            return {"valid": True, "corrected": value_str, "reason": "Looks like a valid email", "confidence": 0.98}
    if field_lower == "phone":
        if basic_valid_phone(value_str):
            return {"valid": True, "corrected": value_str, "reason": "Looks like a phone number", "confidence": 0.95}
    if field_lower == "experience":
        m = re.search(r"(\d+(\.\d+)?)", value_str)
        if m:
            years = float(m.group(1))
            if 0 <= years <= 60:
                corrected = str(int(years)) if years.is_integer() else str(years)
                return {"valid": True, "corrected": corrected, "reason": "Numeric years extracted", "confidence": 0.92}
    if field_lower == "name":
        if len(value_str) >= 2 and re.search(r"[A-Za-z]", value_str):
            return {"valid": True, "corrected": value_str, "reason": "Name looks valid", "confidence": 0.9}

    prompt = f"""
You are a validator assistant. Field: {field}. User value: \"{value_str}\".

Apply medium-strict validation rules:
- For 'email', check format and plausibility.
- For 'phone', extract digits and check length (10+).
- For 'experience', extract numeric years (0-60).
- For 'position', normalize to common job title if obvious (e.g., 'swe' -> 'Software Engineer').
- For 'location', prefer 'City, Country' or 'City, State, Country' and correct small spelling errors.
- For 'techstack', return a cleaned comma-separated list of technology names.

Return ONLY valid JSON with keys:
{{"valid": true|false, "corrected": <string or null>, "reason": <short string>, "confidence": <0.0-1.0 float>}}
Keep response compact and JSON-only.
"""
    out = call_gemini(prompt)
    parsed = safe_json_parse(out)
    if isinstance(parsed, dict):
        return {
            "valid": bool(parsed.get("valid", False)),
            "corrected": parsed.get("corrected", None),
            "reason": str(parsed.get("reason", "") or ""),
            "confidence": float(parsed.get("confidence", 0.0) or 0.0)
        }
    else:
        text = out.strip().lower()
        if "true" in text and "false" not in text:
            return {"valid": True, "corrected": value_str, "reason": "LLM accepted heuristically", "confidence": 0.6}
        return {"valid": False, "corrected": None, "reason": "Could not parse LLM response", "confidence": 0.0}

# ----------------------------
# Generate questions
# ----------------------------
def generate_questions_with_answers(tech_stack: str, language: str = "English") -> Dict[str, Any]:
    if not tech_stack or not tech_stack.strip():
        return {"error": "No tech stack provided"}
    prompt = f"""
You are a senior technical interviewer. Tech stack (comma-separated): {tech_stack}

For each technology, produce JSON mapping technology -> list of 3-5 question objects.
Each question object must contain:
- "q": question text
- "difficulty": "easy"|"medium"|"hard"
- "model_answer": 1-3 sentence model answer
- "rubric": short comma-separated key-points the candidate answer should include

Return ONLY valid JSON and nothing else. Respond in {language}.
"""
    out = call_gemini(prompt)
    parsed = safe_json_parse(out)
    if isinstance(parsed, dict):
        return parsed
    return {"error": "Model did not return parseable JSON", "raw": out}

# ----------------------------
# Grader
# ----------------------------
def grade_answer(candidate_answer: str, model_answer: str, rubric: str) -> Dict[str, Any]:
    prompt = f"""
You are an expert grader. Given a model answer and a rubric of key points, grade the candidate's answer from 0.0 to 1.0.
Return JSON only: {{ "score": <float between 0 and 1>, "feedback": "<brief feedback>" }}
Model answer:
'''{model_answer}'''
Rubric (key points): {rubric}
Candidate answer:
'''{candidate_answer}'''
"""
    out = call_gemini(prompt)
    parsed = safe_json_parse(out)
    if isinstance(parsed, dict) and "score" in parsed:
        s = float(parsed.get("score", 0.0) or 0.0)
        s = max(0.0, min(1.0, s))
        return {"score": s, "feedback": str(parsed.get("feedback", "") or "")}
    m = re.search(r"([0-1](?:\.\d+)?)", out)
    score = float(m.group(1)) if m else 0.0
    feedback = out.strip().replace("\n", " ")[:400]
    return {"score": score, "feedback": feedback}

# ----------------------------
# Stage prompts
# ----------------------------
STAGE_PROMPTS = {
    "greeting": "Greet the candidate and explain the process briefly.",
    "collect_name": "What's your full name?",
    "collect_email": "What's your professional email address?",
    "collect_phone": "What's your phone number? (Include country code if needed)",
    "collect_experience": "How many years of professional experience do you have in technology?",
    "collect_position": "What position(s) are you applying for?",
    "collect_location": "Where are you currently located? (City, Country)",
    "collect_techstack": "Please list your tech stack (languages, frameworks, databases, tools), comma-separated.",
    "confirm_generate": "Thanks — I'll generate targeted technical questions now and quiz you interactively."
}

def prompt_for(stage: str) -> str:
    base = STAGE_PROMPTS.get(stage, "Please respond.")
    if st.session_state.language != "English":
        base += f" Respond in {st.session_state.language}."
    return base

# ----------------------------
# Save function
# ----------------------------
def save_candidate(anonymize: bool = True) -> str:
    data_dir = Path("candidate_data")
    data_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"candidate_{ts}.json"
    candidate = dict(st.session_state.candidate)
    if anonymize:
        for k in ("name", "email", "phone"):
            if k in candidate:
                candidate[k] = "[REDACTED]"
    payload = {
        "candidate": candidate,
        "answers": st.session_state.answers,
        "score": st.session_state.score,
        "messages": st.session_state.messages,
        "ts": ts
    }
    with open(data_dir / filename, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return filename

# ----------------------------
# Assistant stage machine
# ----------------------------
def assistant_reply(user_text: str) -> Tuple[str, str]:
    if detect_exit(user_text):
        return ("Thank you for your time! We've recorded your information. We'll be in touch.", "completed")
    if detect_frustration(user_text) and st.session_state.stage != "greeting":
        return ("I sense you might be confused. Would you like me to repeat or skip this question?", st.session_state.stage)

    stage = st.session_state.stage
    cand = st.session_state.candidate
    text = user_text.strip()

    if stage == "confirm_correction":
        pending = st.session_state.pending_correction or {}
        low = text.lower()
        if low in ("yes", "y", "correct", "ok", "sure"):
            field = pending.get("field")
            corrected = pending.get("corrected")
            if field and corrected is not None:
                cand[field] = corrected
                st.session_state.pending_correction = {}
                next_stage = pending.get("next_stage", "collect_email")
                return (f"Thanks — I've noted the corrected {field}.", next_stage)
            else:
                st.session_state.pending_correction = {}
                return ("Confirmed, but missing corrected value. Please re-enter the value manually.", pending.get("next_stage", "collect_email"))
        elif low in ("no", "n", "incorrect"):
            field = pending.get("field")
            st.session_state.pending_correction = {}
            return (f"Okay — please re-enter your {field}.", pending.get("stage_to_repeat", field))
        else:
            return ("Please reply with 'Yes' or 'No' to confirm the correction.", "confirm_correction")

    if stage == "greeting":
        return (prompt_for("collect_name"), "collect_name")

    if stage == "collect_name":
        if len(text) < 2 or not re.search(r"[A-Za-z]", text):
            return ("That doesn't look like a valid name. Please provide your full name (first and last if possible).", "collect_name")
        v = validate_field_with_llm("name", text)
        if not v["valid"]:
            return (f"I couldn't validate that name: {str(v.get('reason',''))}. Please re-enter your full name.", "collect_name")
        corrected = v.get("corrected") or text
        conf = float(v.get("confidence", 0.0) or 0.0)
        if corrected != text and conf < CONFIRMATION_CONFIDENCE_THRESHOLD:
            st.session_state.pending_correction = {
                "field": "name",
                "original": text,
                "corrected": corrected,
                "confidence": conf,
                "reason": v.get("reason", ""),
                "next_stage": "collect_email",
                "stage_to_repeat": "collect_name"
            }
            return (f"I think you meant: '{corrected}'. Is that correct? (Yes/No)", "confirm_correction")
        cand["name"] = corrected
        return (prompt_for("collect_email"), "collect_email")

    if stage == "collect_email":
        if basic_valid_email(text):
            cand["email"] = text
            return (prompt_for("collect_phone"), "collect_phone")
        v = validate_field_with_llm("email", text)
        if not v["valid"]:
            return (f"That doesn't look like a valid email. {str(v.get('reason',''))}", "collect_email")
        corrected = v.get("corrected") or text
        conf = float(v.get("confidence", 0.0) or 0.0)
        if corrected != text and conf < CONFIRMATION_CONFIDENCE_THRESHOLD:
            st.session_state.pending_correction = {
                "field": "email", "original": text, "corrected": corrected, "confidence": conf,
                "reason": v.get("reason", ""), "next_stage": "collect_phone", "stage_to_repeat": "collect_email"
            }
            return (f"I think you meant: '{corrected}'. Is that correct? (Yes/No)", "confirm_correction")
        cand["email"] = corrected
        return (prompt_for("collect_phone"), "collect_phone")

    if stage == "collect_phone":
        if basic_valid_phone(text):
            cand["phone"] = text
            return (prompt_for("collect_experience"), "collect_experience")
        v = validate_field_with_llm("phone", text)
        if not v["valid"]:
            return (f"That phone number doesn't look valid. {str(v.get('reason',''))}", "collect_phone")
        corrected = v.get("corrected") or text
        conf = float(v.get("confidence", 0.0) or 0.0)
        if corrected != text and conf < CONFIRMATION_CONFIDENCE_THRESHOLD:
            st.session_state.pending_correction = {
                "field": "phone", "original": text, "corrected": corrected, "confidence": conf,
                "reason": v.get("reason",""), "next_stage": "collect_experience", "stage_to_repeat": "collect_phone"
            }
            return (f"I think you meant: '{corrected}'. Is that correct? (Yes/No)", "confirm_correction")
        cand["phone"] = corrected
        return (prompt_for("collect_experience"), "collect_experience")

    if stage == "collect_experience":
        m = re.search(r"(\d+(\.\d+)?)", text)
        if m:
            years = float(m.group(1))
            if 0 <= years <= 60:
                cand["experience"] = str(int(years) if years.is_integer() else years)
                return (prompt_for("collect_position"), "collect_position")
        v = validate_field_with_llm("experience", text)
        if not v["valid"]:
            return (f"Please give experience as a number (e.g., 2 or 3.5). {str(v.get('reason',''))}", "collect_experience")
        corrected = v.get("corrected") or text
        conf = float(v.get("confidence", 0.0) or 0.0)
        if corrected != text and conf < CONFIRMATION_CONFIDENCE_THRESHOLD:
            st.session_state.pending_correction = {
                "field": "experience", "original": text, "corrected": corrected, "confidence": conf,
                "reason": v.get("reason",""), "next_stage": "collect_position", "stage_to_repeat": "collect_experience"
            }
            return (f"I think you meant: '{corrected}' years. Is that correct? (Yes/No)", "confirm_correction")
        cand["experience"] = corrected
        return (prompt_for("collect_position"), "collect_position")

    if stage == "collect_position":
        v = validate_field_with_llm("position", text)
        if not v["valid"]:
            return (f"That position looks unclear. {str(v.get('reason','Please provide a standard title like Software Engineer, Data Analyst, etc.'))}", "collect_position")
        corrected = v.get("corrected") or text
        conf = float(v.get("confidence", 0.0) or 0.0)
        if corrected != text and conf < CONFIRMATION_CONFIDENCE_THRESHOLD:
            st.session_state.pending_correction = {
                "field": "position", "original": text, "corrected": corrected, "confidence": conf,
                "reason": v.get("reason",""), "next_stage": "collect_location", "stage_to_repeat": "collect_position"
            }
            return (f"I think you meant: '{corrected}'. Is that correct? (Yes/No)", "confirm_correction")
        cand["position"] = corrected
        return (prompt_for("collect_location"), "collect_location")

    if stage == "collect_location":
        v = validate_field_with_llm("location", text)
        if not v["valid"]:
            return (f"Please provide a location in City, Country format. {str(v.get('reason',''))}", "collect_location")
        corrected = v.get("corrected") or text
        conf = float(v.get("confidence", 0.0) or 0.0)
        if corrected != text and conf < CONFIRMATION_CONFIDENCE_THRESHOLD:
            st.session_state.pending_correction = {
                "field": "location", "original": text, "corrected": corrected, "confidence": conf,
                "reason": v.get("reason",""), "next_stage": "collect_techstack", "stage_to_repeat": "collect_location"
            }
            return (f"I think you meant: '{corrected}'. Is that correct? (Yes/No)", "confirm_correction")
        cand["location"] = corrected
        return (prompt_for("collect_techstack"), "collect_techstack")

    if stage == "collect_techstack":
        v = validate_field_with_llm("techstack", text)
        if not v["valid"]:
            return (f"Tech stack unclear: {str(v.get('reason','Please list languages, frameworks, DBs, tools separated by commas.'))}", "collect_techstack")
        corrected = v.get("corrected") or text
        conf = float(v.get("confidence", 0.0) or 0.0)
        if corrected != text and conf < CONFIRMATION_CONFIDENCE_THRESHOLD:
            st.session_state.pending_correction = {
                "field": "techstack", "original": text, "corrected": corrected, "confidence": conf,
                "reason": v.get("reason",""), "next_stage": "confirm_generate", "stage_to_repeat": "collect_techstack"
            }
            return (f"I parsed your tech stack as: '{corrected}'. Is that correct? (Yes/No)", "confirm_correction")
        cand["techstack"] = corrected
        return (prompt_for("confirm_generate"), "confirm_generate")

    if stage == "confirm_generate":
        return ("Generating targeted technical questions now. Ready to proceed?", "generating_questions")

    if stage == "quiz_asking":
        return ("Please answer the current question.", "quiz_asking")

    return ("Sorry, I didn't understand that. Please rephrase.", stage)

# ----------------------------
# Main UI & Flow
# ----------------------------
st.title("TalentScout AI — Hiring Assistant")

# Render messages
for m in st.session_state.messages:
    role = m.get("role", "assistant")
    content = m.get("content", "")
    if role == "user":
        st.markdown(f"<div class='chat-message user'><div class='meta'>You</div><div>{content}</div></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='chat-message assistant'><div class='meta'>TalentScout AI</div><div>{content}</div></div>", unsafe_allow_html=True)

# First-run greeting
if not st.session_state.messages:
    greeting = (
        "Hello! I'm TalentScout's hiring assistant. I'll collect some basic info (name, email, phone, experience, "
        "position, location, tech stack). Then I'll generate 3–5 technical questions per technology and quiz you one-by-one. "
        "Type 'exit' anytime to end. What's your full name?"
    )
    st.session_state.messages.append({"role": "assistant", "content": greeting})
    st.session_state.stage = "collect_name"
    st.rerun()

# Hide main chat input during quiz (and completed)
show_main_input = st.session_state.stage not in ["quiz_asking", "completed"]

# Main input area (Option B: input box + Send button below) — only when appropriate
user_input_value = None
send_clicked = False
if show_main_input:
    user_input_value = st.text_input("Your response", key="user_response_input")
    send_clicked = st.button("Send", use_container_width=True)

# Handle send click
if send_clicked and user_input_value is not None:
    # append user message
    st.session_state.messages.append({"role": "user", "content": user_input_value})
    # sentiment quick call
    try:
        sent_prompt = f"You are a sentiment classifier. Output a single word: positive, neutral, or negative. Text: '''{user_input_value}'''"
        sent_out = call_gemini(sent_prompt)
        sent_parsed = (sent_out.strip().split()[0].lower() if sent_out else "neutral")
        sent_score_map = {"positive": 0.8, "neutral": 0.0, "negative": -0.6}
        sent_score = sent_score_map.get(sent_parsed, 0.0)
    except Exception:
        sent_score = 0.0
    st.session_state.sentiment_scores.append(sent_score)

    assistant_text, next_stage = assistant_reply(user_input_value)
    st.session_state.messages.append({"role": "assistant", "content": assistant_text})
    st.session_state.stage = next_stage

    # Immediately generate questions if assistant moved to confirm_generate / generating_questions
    if next_stage in ("confirm_generate", "generating_questions"):
        # update stage to generating and generate without waiting for another user message
        st.session_state.messages.append({"role": "assistant", "content": "Generating targeted technical questions based on your tech stack... (this may take a few seconds)"})
        st.session_state.stage = "generating_questions"

        techstack = st.session_state.candidate.get("techstack", "")
        start = time.time()
        qjson = generate_questions_with_answers(techstack, language=st.session_state.language)
        st.session_state.response_times.append(time.time() - start)
        if isinstance(qjson, dict) and "error" not in qjson:
            st.session_state.questions_json = qjson
            quiz = []
            for tech, qlist in qjson.items():
                for qobj in qlist:
                    q = qobj.get("q", "")
                    mod = qobj.get("model_answer", "")
                    diff = qobj.get("difficulty", "medium")
                    rubric = qobj.get("rubric", "")
                    quiz.append((tech, {"q": q, "model_answer": mod, "difficulty": diff, "rubric": rubric}))
            st.session_state.quiz_list = quiz
            st.session_state.quiz_index = 0
            st.session_state.answers = []
            st.session_state.score = 0.0
            if quiz:
                st.session_state.messages.append({"role": "assistant", "content": "Let's start the quiz. I'll ask one question at a time."})
                tech0, q0 = quiz[0]
                st.session_state.messages.append({"role": "assistant", "content": f"[{tech0} | {q0['difficulty']}] {q0['q']}"})
                st.session_state.stage = "quiz_asking"
            else:
                st.session_state.messages.append({"role": "assistant", "content": "No questions generated. Ending interview."})
                st.session_state.stage = "completed"
                save_candidate(anonymize=True)
        else:
            raw = qjson.get("raw", str(qjson))
            st.session_state.messages.append({"role": "assistant", "content": "Could not parse generated questions. Raw output follows (safe):"})
            st.session_state.messages.append({"role": "assistant", "content": raw})
            st.session_state.stage = "completed"
            save_candidate(anonymize=True)

    st.rerun()

# If stage transitioned externally to quiz_starting/generating_questions (safety)
if st.session_state.stage == "generating_questions" and st.session_state.questions_json == {}:
    # generate now
    st.session_state.messages.append({"role": "assistant", "content": "Generating targeted technical questions based on your tech stack... (this may take a few seconds)"})
    techstack = st.session_state.candidate.get("techstack", "")
    start = time.time()
    qjson = generate_questions_with_answers(techstack, language=st.session_state.language)
    st.session_state.response_times.append(time.time() - start)
    if isinstance(qjson, dict) and "error" not in qjson:
        st.session_state.questions_json = qjson
        quiz = []
        for tech, qlist in qjson.items():
            for qobj in qlist:
                q = qobj.get("q", "")
                mod = qobj.get("model_answer", "")
                diff = qobj.get("difficulty", "medium")
                rubric = qobj.get("rubric", "")
                quiz.append((tech, {"q": q, "model_answer": mod, "difficulty": diff, "rubric": rubric}))
        st.session_state.quiz_list = quiz
        st.session_state.quiz_index = 0
        st.session_state.answers = []
        st.session_state.score = 0.0
        if quiz:
            st.session_state.messages.append({"role": "assistant", "content": "Let's start the quiz. I'll ask one question at a time."})
            tech0, q0 = quiz[0]
            st.session_state.messages.append({"role": "assistant", "content": f"[{tech0} | {q0['difficulty']}] {q0['q']}"})
            st.session_state.stage = "quiz_asking"
        else:
            st.session_state.messages.append({"role": "assistant", "content": "No questions generated. Ending interview."})
            st.session_state.stage = "completed"
            save_candidate(anonymize=True)
    else:
        raw = qjson.get("raw", str(qjson))
        st.session_state.messages.append({"role": "assistant", "content": "Could not parse generated questions. Raw output follows (safe):"})
        st.session_state.messages.append({"role": "assistant", "content": raw})
        st.session_state.stage = "completed"
        save_candidate(anonymize=True)
    st.rerun()

# Quiz answering UI (rendered right below the question bubble)
if st.session_state.stage == "quiz_asking":
    # show input directly below the last question bubble
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Your answer:**")
    answer_text = st.text_area("Type your answer here...", key="quiz_answer_area", height=160, label_visibility="collapsed")
    submit_answer = st.button("Submit Answer", use_container_width=True)
    if submit_answer and answer_text is not None and answer_text.strip():
        idx = st.session_state.quiz_index
        tech, qobj = st.session_state.quiz_list[idx]
        # add user answer bubble
        st.session_state.messages.append({"role": "user", "content": answer_text.strip()})
        model_ans = qobj.get("model_answer", "")
        rubric = qobj.get("rubric", "")
        start = time.time()
        grade = grade_answer(answer_text, model_ans, rubric)
        st.session_state.response_times.append(time.time() - start)
        s = float(grade.get("score", 0.0))
        fb = grade.get("feedback", "")
        st.session_state.answers.append({
            "tech": tech,
            "question": qobj.get("q", ""),
            "difficulty": qobj.get("difficulty", ""),
            "candidate_answer": answer_text,
            "model_answer": model_ans,
            "rubric": rubric,
            "score": s,
            "feedback": fb
        })
        st.session_state.score += s
        st.session_state.messages.append({"role": "assistant", "content": f"Score: {s:.2f} — {fb}"})
        st.session_state.quiz_index += 1
        if st.session_state.quiz_index < len(st.session_state.quiz_list):
            nt, nq = st.session_state.quiz_list[st.session_state.quiz_index]
            st.session_state.messages.append({"role": "assistant", "content": "Next question:"})
            st.session_state.messages.append({"role": "assistant", "content": f"[{nt} | {nq['difficulty']}] {nq['q']}"})
            st.rerun()
        else:
            total_q = len(st.session_state.quiz_list)
            total_score = st.session_state.score
            avg = total_score / total_q if total_q else 0.0
            rec = "Strong fit" if avg >= 0.7 else "Consider further interview" if avg >= 0.4 else "Not recommended"
            st.session_state.messages.append({"role": "assistant", "content": f"Quiz complete — total score {total_score:.2f}, average {avg:.2f}. Recommendation: {rec}"})
            st.session_state.stage = "completed"
            save_candidate(anonymize=True)
            st.rerun()

# Completed UI
if st.session_state.stage == "completed":
    st.markdown("<div class='success-box'><strong>✅ Interview Completed</strong><p>Your anonymized responses were saved.</p></div>", unsafe_allow_html=True)
    if st.button("Start new interview", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

//final
