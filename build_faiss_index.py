import os
import re
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

WHATSAPP_FILE = os.getenv("WHATSAPP_FILE", "chat.txt")
INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "metadata.json"

def parse_whatsapp_chat(file_path):
    messages = []
    pattern = re.compile(r'^\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}\s?(?:am|pm)? - (.*?): (.*)$', re.MULTILINE)
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            matches = pattern.findall(content)
            for sender, message in matches:
                if "<Media omitted>" not in message and "Messages and calls are end-to-end encrypted" not in message:
                    messages.append(f"{sender}: {message.strip()}")
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}")
    return messages

def build_index():
    print("Loading messages...")
    messages = parse_whatsapp_chat(WHATSAPP_FILE)
    if not messages:
        print(
            f"No chat export found at {WHATSAPP_FILE}. Give your WhatsApp chat here, "
            "or set WHATSAPP_FILE to a local export file."
        )
        return
    
    print(f"Parsed {len(messages)} messages.")
    
    chunk_size = 5
    chunks = []
    for i in range(0, len(messages), chunk_size):
        chunk = "\n".join(messages[i:i+chunk_size])
        chunks.append(chunk)
        
    print(f"Created {len(chunks)} contextual memory chunks.")

    print("Loading local offline embedding model (this may take a few seconds to download on first run)...")
    # This model runs entirely offline, meaning zero API limits!
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # 384 is the embedding dimension for all-MiniLM-L6-v2
    dimension = 384
    index = faiss.IndexFlatL2(dimension)
    
    # Generate embeddings for all chunks locally
    print("Generating offline embeddings... (this will take a minute or two)")
    embeddings = model.encode(chunks, show_progress_bar=True)
    
    print("Adding embeddings to FAISS database...")
    index.add(np.array(embeddings).astype('float32'))
    
    print("\nSaving FAISS Database...")
    faiss.write_index(index, INDEX_FILE)
    
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False)
        
    print("Offline database built successfully! You can now use the RAG chatbot.")

if __name__ == "__main__":
    build_index()
