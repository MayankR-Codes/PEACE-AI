import os
import json
import faiss
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
import requests

load_dotenv()

app = FastAPI()

# Enable CORS so your frontend can communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, change this to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold our AI brain
INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "metadata.json"
index = None
metadata = None
embedding_model = None
gemini_client = None
chat_session = None

# We run this when the server starts so it's instantly ready
@app.on_event("startup")
def load_brain():
    global index, metadata, embedding_model, gemini_client
    print("Loading FAISS Memory Database...")
    if os.path.exists(INDEX_FILE) and os.path.exists(METADATA_FILE):
        index = faiss.read_index(INDEX_FILE)
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        print("Database loaded.")
    else:
        print("WARNING: Database not found. Run build_faiss_index.py first!")

    print("Using HuggingFace API for embeddings to save memory...")
    
    print("Initializing Gemini Client...")
    gemini_client = genai.Client()
    print("Backend API is READY!")

class ChatRequest(BaseModel):
    message: str

def get_rag_context(user_input, top_k=15):
    if index is None or metadata is None:
        return ""
    try:
        url = "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
        res = requests.post(url, json={"inputs": [user_input]})
        query_embedding = res.json()[0]
        query_embedding_np = np.array([query_embedding]).astype('float32')
        distances, indices = index.search(query_embedding_np, top_k)
        
        context_chunks = []
        for idx in indices[0]:
            if idx != -1 and idx < len(metadata):
                context_chunks.append(metadata[idx])
        return "\n\n...[Memory Gap]...\n\n".join(context_chunks)
    except Exception as e:
        print(f"Error retrieving memory: {e}")
        return ""

@app.get("/init")
def init_chat():
    """
    Call this when the frontend loads. It resets the chat session and returns the welcome message.
    """
    global chat_session
    chat_session = None # Reset session on reload
    
    welcome_message = "Hi beautiful ❤️ I'm Peace AI. Mayank built me specially for you. I'm here to chat, make you smile, remind you how loved you are, and keep you company anytime."
    return {"reply": welcome_message}

@app.post("/chat")
def chat(req: ChatRequest):
    global chat_session
    
    # 1. Retrieve Memories
    retrieved_context = get_rag_context(req.message)
    
    # 2. Build the System Prompt
    system_instruction = f"""
    You are an AI chatbot designed to emulate the dynamics of a relationship based on a real chat history. 
    You understand and can converse in English, Romanized Bengali (Benglish), and Romanized Hindi (Hinglish).
    
    Below are relevant memories retrieved from our past WhatsApp chats related to the user's current message.
    Use these specific past interactions as context to understand the tone, inside jokes, and how to reply.
    
    Whenever I talk to you, respond naturally using the same mix of English, Benglish, or Hinglish that I use, 
    drawing inspiration directly from these memories. Do not sound like an AI.
    
    --- Retrieved Memories ---
    {retrieved_context}
    --------------------------
    """
    
    # 3. Create session if it doesn't exist
    if chat_session is None:
        chat_session = gemini_client.chats.create(
            model="gemini-3.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
            )
        )
        
    import time
    
    # 4. Send message to AI with auto-retry for 503 errors
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = chat_session.send_message(req.message)
            return {"reply": response.text}
        except Exception as e:
            error_msg = str(e)
            if '503' in error_msg and attempt < max_retries - 1:
                print(f"[API is busy. Retrying in 5 seconds... (Attempt {attempt + 1}/{max_retries})]")
                time.sleep(5)
            else:
                return {"reply": f"Sorry, I had a little brain freeze! ({error_msg})"}
