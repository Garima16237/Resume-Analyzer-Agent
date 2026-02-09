# ===============================
# Resume Intelligence Platform - AI Hiring Decision System
# ===============================
import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()

# --------------------------------------------------
# Streamlit config
# --------------------------------------------------
st.set_page_config(page_title="AI Resume Intelligence Platform", page_icon="🧠", layout="wide")

# --------------------------------------------------
# Initialize LLM
# --------------------------------------------------
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0.2
)

# --------------------------------------------------
# Memory
# --------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "resumes" not in st.session_state:
    st.session_state.resumes = []   # for ranking

# --------------------------------------------------
# Agent runner
# --------------------------------------------------
def run_agent(prompt: str) -> str:
    st.session_state.chat_history.append(HumanMessage(content=prompt))
    response = llm.invoke(st.session_state.chat_history)
    st.session_state.chat_history.append(AIMessage(content=response.content))
    return response.content

# --------------------------------------------------
# Resume parsers
# --------------------------------------------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text


def extract_text_from_docx(file):
    doc = Document(file)
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text_from_txt(file):
    return file.read().decode("utf-8")


def extract_resume_text(file):
    if file.name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    elif file.name.endswith(".docx"):
        return extract_text_from_docx(file)
    elif file.name.endswith(".txt"):
        return extract_text_from_txt(file)
    return ""

# --------------------------------------------------
# AI Functions
# --------------------------------------------------
def analyze_resume(resume_text, job_role):
    prompt = f"""
You are an AI Resume Intelligence Agent.

Analyze this resume for the role: {job_role}

Return strictly in structured format:

SCORES:
Skill_Match (0-100):
Experience_Fit (0-100):
ATS_Score (0-100):
Role_Fit (0-100):
Final_Score (0-100):

STRENGTHS:
-

WEAKNESSES:
-

SKILL_GAPS:
-

HIRING_DECISION:
(Hire / Strong Hire / Maybe / Reject)

AI_RECOMMENDATION:

Resume:
{resume_text}
"""
    return run_agent(prompt)


def compare_resumes(resumes, job_role):
    all_text = ""
    for i, r in enumerate(resumes):
        all_text += f"\n\nResume {i+1}:\n{r['text']}"

    prompt = f"""
You are an AI Hiring Decision Engine.

Rank the following resumes for the role: {job_role}

Return in this format:

RANKING:
1. Resume X - Score: __%
2. Resume Y - Score: __%
3. Resume Z - Score: __%

WINNER:
Resume __

DECISION_CONFIDENCE (0-100):

REASONS:
-

HIRING_RECOMMENDATION:

IMPROVEMENT_TIPS_FOR_OTHERS:

Resumes:
{all_text}
"""
    return run_agent(prompt)

# --------------------------------------------------
# UI
# --------------------------------------------------
st.title("🧠 AI Resume Intelligence Platform")

mode = st.radio("Select Mode", ["Single Resume Analysis", "Compare & Rank Resumes (AI Hiring Mode)"])

# ==============================
# Single Resume Mode
# ==============================
if mode == "Single Resume Analysis":
    job_role = st.text_input("🎯 Target Job Role")
    file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt"])

    if file and job_role:
        resume_text = extract_resume_text(file)

        if st.button("🔍 Analyze Resume"):
            with st.spinner("Running AI analysis..."):
                result = analyze_resume(resume_text, job_role)

            st.subheader("📊 AI Resume Intelligence Report")
            st.markdown(result)

# ==============================
# Compare & Rank Mode
# ==============================
if mode == "Compare & Rank Resumes (AI Hiring Mode)":
    st.header("🏆 AI Hiring Decision System")

    job_role = st.text_input("🎯 Target Job Role", key="rank_role")

    files = st.file_uploader("Upload Multiple Resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)

    if files:
        st.session_state.resumes = []
        for f in files:
            text = extract_resume_text(f)
            st.session_state.resumes.append({"name": f.name, "text": text})

        st.success(f"{len(files)} resumes loaded")

    if st.button("⚖️ AI Rank Candidates"):
        if job_role and len(st.session_state.resumes) >= 2:
            with st.spinner("AI is ranking candidates..."):
                result = compare_resumes(st.session_state.resumes, job_role)

            st.subheader("🏆 AI Hiring Decision Output")
            st.markdown(result)
        else:
            st.error("Upload at least 2 resumes and enter job role")

    if st.button("🧹 Clear Resume Pool"):
        st.session_state.resumes = []
        st.success("Resume pool cleared")

# --------------------------------------------------
# Memory Viewer
# --------------------------------------------------
with st.expander("🧠 AI Session Memory"):
    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            role = "USER" if isinstance(msg, HumanMessage) else "AI"
            st.write(f"**{role}**: {msg.content}")
    else:
        st.write("No AI memory yet.")
