import json
import os
import re

# ==========================================
# CONFIGURATION
# ==========================================
# IMPORTANT: Update these if I guessed them wrong!
# USER_NAME is you. BOT_NAME is your girlfriend.
USER_NAME = "Heal"
BOT_NAME = "Mayank"
WHATSAPP_FILE = os.getenv("WHATSAPP_FILE", "chat.txt")
OUTPUT_FILE = "training_data.jsonl"
# ==========================================

def parse_whatsapp_chat(file_path):
    messages = []
    pattern = re.compile(r'^\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}\s?(?:am|pm)? - (.*?): (.*)$', re.MULTILINE)
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            matches = pattern.findall(content)
            for sender, message in matches:
                if "<Media omitted>" not in message and "Messages and calls are end-to-end encrypted" not in message:
                    messages.append({"sender": sender, "message": message.strip()})
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}")
    
    return messages

def prepare_dataset():
    messages = parse_whatsapp_chat(WHATSAPP_FILE)
    if not messages:
        print(
            f"No chat export found at {WHATSAPP_FILE}. Give your WhatsApp chat here, "
            "or set WHATSAPP_FILE to a local export file."
        )
        return

    print(f"Parsed {len(messages)} messages. Preparing fine-tuning dataset...")
    
    dataset = []
    
    # Group consecutive messages by the same sender
    grouped_messages = []
    current_sender = None
    current_text = ""
    
    for msg in messages:
        sender = msg['sender'].strip()
        text = msg['message'].strip()
        
        if sender == current_sender:
            current_text += "\n" + text
        else:
            if current_sender is not None:
                grouped_messages.append({"sender": current_sender, "text": current_text})
            current_sender = sender
            current_text = text
            
    # Append the last one
    if current_sender is not None:
        grouped_messages.append({"sender": current_sender, "text": current_text})

    print(f"Grouped into {len(grouped_messages)} blocks of thoughts.")

    # Create Input/Output pairs
    # Input = User message, Output = Bot message
    for i in range(len(grouped_messages) - 1):
        msg1 = grouped_messages[i]
        msg2 = grouped_messages[i+1]
        
        # If You spoke, and then She replied, that is a valid training pair!
        if msg1['sender'] == USER_NAME and msg2['sender'] == BOT_NAME:
            dataset.append({
                "text_input": msg1['text'],
                "output": msg2['text']
            })

    print(f"Successfully created {len(dataset)} training pairs (Q&A).")
    
    # Save to JSONL
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"Saved dataset to {OUTPUT_FILE}")

if __name__ == "__main__":
    prepare_dataset()
