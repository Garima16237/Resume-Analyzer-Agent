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
st.set_page_config(
    page_title="Resume Analyzer Agent",
    page_icon="📄",
    layout="wide"
)

# --------------------------------------------------
# Initialize LLM
# --------------------------------------------------
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0.3
)

# --------------------------------------------------
# Short-term memory (SAFE, VERSION-PROOF)
# --------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def run_agent(prompt: str) -> str:
    """Run LLM with short-term memory"""
    st.session_state.chat_history.append(HumanMessage(content=prompt))

    response = llm.invoke(st.session_state.chat_history)

    st.session_state.chat_history.append(
        AIMessage(content=response.content)
    )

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
# Resume analysis
# --------------------------------------------------
def analyze_resume(resume_text, job_role):
    prompt = f"""
You are an expert Resume Analyzer and ATS Optimization Agent.

Analyze the resume for the role of: {job_role}

Respond in this exact structure:

1. Role Fit Score (0–100)
2. Strengths
3. Weaknesses / Gaps
4. Missing Skills
5. ATS Optimization Suggestions
6. Resume Improvement Suggestions
7. Final Summary Advice

Resume Content:
{resume_text}
"""
    return run_agent(prompt)


# --------------------------------------------------
# UI
# --------------------------------------------------
st.title("📄 Resume Analyzer Agent")

st.write(
    "Upload your resume (PDF, DOCX, or TXT) to get role-fit analysis, "
    "ATS optimization tips, and improvement suggestions."
)

col1, col2 = st.columns(2)

with col1:
    job_role = st.text_input(
        "🎯 Target Job Role",
        placeholder="e.g. Data Analyst, Backend Engineer"
    )

with col2:
    uploaded_file = st.file_uploader(
        "📤 Upload Resume",
        type=["pdf", "docx", "txt"]
    )

# --------------------------------------------------
# Run analysis
# --------------------------------------------------
if uploaded_file and job_role:
    resume_text = extract_resume_text(uploaded_file)

    if st.button("🔍 Analyze Resume"):
        with st.spinner("Analyzing resume..."):
            result = analyze_resume(resume_text, job_role)

        st.subheader("📊 Resume Analysis Result")
        st.markdown(result)

# --------------------------------------------------
# Memory viewer
# --------------------------------------------------
with st.expander("🧠 Short-Term Memory (Session)"):
    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            role = "USER" if isinstance(msg, HumanMessage) else "AI"
            st.write(f"**{role}**: {msg.content}")
    else:
        st.write("No conversation history yet.")
