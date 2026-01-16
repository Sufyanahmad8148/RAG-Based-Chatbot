import os
import gradio as gr
from PIL import Image
import fitz  # PyMuPDF
from langchain_groq import ChatGroq
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- CONFIGURATION ---
# SECURITY NOTE: We load the key from the environment. 
# Do NOT hardcode your key here if you push to GitHub.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Global variables
vector_store = None
page_images = []

def render_pdf_page(file_path, page_num):
    """Helper to render a specific page using PyMuPDF"""
    try:
        doc = fitz.open(file_path)
        page = doc.load_page(page_num)
        pix = page.get_pixmap()
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return img
    except Exception as e:
        print(f"Render Error: {e}")
        return None

def process_pdf(file):
    global vector_store, page_images
    
    if not GROQ_API_KEY:
        return "❌ Error: API Key missing. Please set GROQ_API_KEY in your environment.", None

    if file is None:
        return "⚠️ Please upload a PDF file first.", None
    
    print(f"Processing file: {file.name}")
    
    # PART 1: VISUALS (Using PyMuPDF)
    page_images = []
    preview_image = None
    image_status = "✅ Images Loaded Successfully"
    
    try:
        doc = fitz.open(file.name)
        if len(doc) > 0:
            preview_image = render_pdf_page(file.name, 0)
            for i in range(len(doc)):
                page_images.append(file.name) 
    except Exception as e:
        image_status = f"❌ Image Error: {str(e)}"
    
    # PART 2: THE BRAIN
    try:
        loader = PyPDFLoader(file.name)
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        final_documents = text_splitter.split_documents(docs)
        
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = FAISS.from_documents(final_documents, embeddings)
            
    except Exception as e:
        return f"Error processing text: {str(e)}", None
    
    return f"✅ Text Ready. {image_status}. Ask me anything!", preview_image

def answer_question(question):
    global vector_store, page_images
    
    if not GROQ_API_KEY:
        return "❌ Error: API Key missing.", None
    
    if vector_store is None:
        return "⚠️ System not ready. Upload a PDF first!", None
        
    try:
        llm = ChatGroq(api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile")
    except Exception as e:
        return f"LLM Error: {e}", None
        
    template = """
    Answer the question based strictly on the provided context.
    <context>
    {context}
    </context>
    Question: {question}
    """
    prompt = PromptTemplate.from_template(template)
        
    try:
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        
        response = qa_chain.invoke({"query": question})
        answer_text = response['result']
        source_docs = response['source_documents']
                
        source_image = None
        if source_docs:
            first_match = source_docs[0]
            page_num = first_match.metadata.get('page', 0)
            answer_text += f"\n\n(Source: Page {page_num + 1})"
            
            if page_images and page_num < len(page_images):
                pdf_path = page_images[page_num]
                source_image = render_pdf_page(pdf_path, page_num)
                        
        return answer_text, source_image
            
    except Exception as e:
        return f"Error generating answer: {str(e)}", None

# --- UI ---
with gr.Blocks(theme=gr.themes.Soft(), title="RAG Chatbot") as demo:
    gr.Markdown("# 🤖 Enhanced RAG Chatbot")
        
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="1. Upload PDF", file_types=[".pdf"])
            process_btn = gr.Button("2. Process Document", variant="primary")
            status_output = gr.Textbox(label="Status", interactive=False)
                        
            user_question = gr.Textbox(label="3. Your Question")
            submit_btn = gr.Button("Get Answer")
            bot_answer = gr.Textbox(label="AI Answer", lines=8)
        
        with gr.Column(scale=1):
            gr.Markdown("### 📄 Document Viewer")
            page_display = gr.Image(label="Page Context", type="pil", interactive=False)
            
    process_btn.click(fn=process_pdf, inputs=file_input, outputs=[status_output, page_display])
    submit_btn.click(fn=answer_question, inputs=user_question, outputs=[bot_answer, page_display])

if __name__ == "__main__":
    demo.launch(ssr_mode=False)