import os
import json
import time
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "metadata.json"

def get_rag_context(user_input, embedding_model, index, metadata, top_k=10):
    """
    Embeds the user's input, searches the FAISS database for the closest
    memories, and returns them as a single context string.
    """
    try:
        # Embed the user's message using the local model
        query_embedding = embedding_model.encode([user_input])
        query_embedding_np = np.array(query_embedding).astype('float32')
        
        # Search the FAISS index for the top K closest memories
        distances, indices = index.search(query_embedding_np, top_k)
        
        # Build the context string
        context_chunks = []
        for idx in indices[0]:
            if idx != -1 and idx < len(metadata):
                context_chunks.append(metadata[idx])
                
        # Join the retrieved chunks together
        return "\n\n...[Memory Gap]...\n\n".join(context_chunks)
        
    except Exception as e:
        print(f"Error retrieving memory: {e}")
        return ""

def chat_with_bot():
    print("\n--- Starting RAG-Powered Chatbot ---")
    
    if not os.path.exists(INDEX_FILE) or not os.path.exists(METADATA_FILE):
        print("Database not found! Please run 'python build_faiss_index.py' first.")
        return
        
    print("Loading FAISS Memory Database...")
    index = faiss.read_index(INDEX_FILE)
    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
        
    print("Loading offline embedding model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Database loaded successfully.")
    
    try:
        client = genai.Client()
    except Exception as e:
        print(f"Failed to initialize client: {e}")
        return
        
    print("\nType 'quit' to exit.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit']:
            break
            
        # 1. Retrieve Memories
        print("[Retrieving relevant memories...]")
        retrieved_context = get_rag_context(user_input, embedding_model, index, metadata, top_k=15)
        
        # 2. Build the System Prompt with the retrieved memories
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
        
        try:
            # 3. Create a fresh chat session with the newly constructed prompt
            chat = client.chats.create(
                model="gemini-3.6-flash",
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.7,
                )
            )
        except Exception as e:
            print(f"Error starting chat: {e}")
            continue
            
        # 4. Send the message with auto-retry for 503 errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = chat.send_message(user_input)
                print(f"Bot: {response.text}")
                break
            except Exception as e:
                error_msg = str(e)
                if '503' in error_msg and attempt < max_retries - 1:
                    print(f"[API is busy. Retrying in 5 seconds... (Attempt {attempt + 1}/{max_retries})]")
                    time.sleep(5)
                else:
                    print(f"Error getting response: {e}")
                    break

if __name__ == "__main__":
    chat_with_bot()
