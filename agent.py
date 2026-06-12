import os
import sqlite3
import PyPDF2
import streamlit as st
from typing_extensions import TypedDict
from constants import gemini_key
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

os.environ["GOOGLE_API_KEY"] = gemini_key
if not os.path.exists("uploads"):
    os.makedirs("uploads")

conn = sqlite3.connect("library.db", check_same_thread=False)
c = conn.cursor()

c.execute('''CREATE TABLE IF NOT EXISTS documents
             (id INTEGER PRIMARY KEY AUTOINCREMENT, 
              filename TEXT, 
              filepath TEXT,
              upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
conn.commit()

def enforce_file_limit():
    c.execute("SELECT id, filepath FROM documents ORDER BY upload_time ASC")
    records = c.fetchall()
    
    if len(records) > 7:
        excess = len(records) - 7
        for i in range(excess):
            doc_id, filepath = records[i]
            if os.path.exists(filepath):
                os.remove(filepath)
            c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        conn.commit()

def save_file_to_db(uploaded_file):
    """Saves the file and enforces the limit."""
    filepath = os.path.join("uploads", uploaded_file.name)
    with open(filepath, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    c.execute("INSERT INTO documents (filename, filepath) VALUES (?, ?)", (uploaded_file.name, filepath))
    conn.commit()
    enforce_file_limit()
    return filepath

def extract_text_from_pdf(pdf_file_path_or_object):
    pdf_reader = PyPDF2.PdfReader(pdf_file_path_or_object)
    text = ""
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text
class GraphState(TypedDict):
    pdf_text: str
    user_question: str
    final_answer: str

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.3)

def summarize_document(state: GraphState):
    text = state["pdf_text"]
    prompt = f"Please read the following text and provide a highly detailed, well-structured summary:\n\n{text}"
    chain = llm | StrOutputParser()
    return {"final_answer": chain.invoke(prompt)}

def answer_question(state: GraphState):
    text = state["pdf_text"]
    question = state["user_question"]
    prompt = f"Based ONLY on the following text, answer the user's question.\n\nText: {text}\n\nQuestion: {question}"
    chain = llm | StrOutputParser()
    return {"final_answer": chain.invoke(prompt)}

def route_query(state: GraphState):
    if state["user_question"] != "": return "qa_node"
    else: return "summary_node"

workflow = StateGraph(GraphState)
workflow.add_node("summary_node", summarize_document)
workflow.add_node("qa_node", answer_question)
workflow.set_conditional_entry_point(route_query, {"qa_node": "qa_node", "summary_node": "summary_node"})
workflow.add_edge("summary_node", END)
workflow.add_edge("qa_node", END)
app = workflow.compile()

st.title("LangGraph Document Agent")

st.sidebar.title("📚 My Document Library")
st.sidebar.write("Holds up to 7 recent PDFs. Older files are automatically removed.")

c.execute("SELECT filename, filepath FROM documents ORDER BY upload_time DESC")
saved_docs = c.fetchall()

document_text = ""
active_doc_name = ""

uploaded_file = st.sidebar.file_uploader("Upload a NEW PDF", type="pdf")
if uploaded_file is not None:
    if uploaded_file.name not in [doc[0] for doc in saved_docs]:
        save_file_to_db(uploaded_file)
        st.sidebar.success(f"Saved {uploaded_file.name} to database!")
        st.rerun()
if saved_docs:
    doc_names = [doc[0] for doc in saved_docs]
    selected_name = st.selectbox("Select a file from your database:", doc_names)
    active_doc_name = selected_name
    
    selected_doc_path = next(doc[1] for doc in saved_docs if doc[0] == selected_name)
    document_text = extract_text_from_pdf(selected_doc_path)[:30000] # Kept your 30k safety limit

if document_text != "":
    st.success(f"Currently Analyzing: **{active_doc_name}**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Option 1: Overview")
        if st.button("Generate Summary"):
            with st.spinner("Graph is routing to the Summarizer Node..."):
                initial_state = {"pdf_text": document_text, "user_question": "", "final_answer": ""}
                result = app.invoke(initial_state)
                st.write(result["final_answer"])
                
    with col2:
        st.write("### Option 2: Q/A")
        question_input = st.text_input("Ask a question about the PDF:")
        if st.button("Ask Agent"):
            if question_input:
                with st.spinner("Graph is routing to the Q&A Node..."):
                    initial_state = {"pdf_text": document_text, "user_question": question_input, "final_answer": ""}
                    result = app.invoke(initial_state)
                    st.success(result["final_answer"])
            else:
                st.warning("Please type a question first!")