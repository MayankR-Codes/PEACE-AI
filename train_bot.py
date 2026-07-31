import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

def start_training():
    print("Initializing Google Gemini API...")
    try:
        client = genai.Client()
    except Exception as e:
        print(f"Failed to initialize client: {e}")
        return

    dataset_file = "training_data.jsonl"
    if not os.path.exists(dataset_file):
        print(f"Error: {dataset_file} not found. Run prepare_dataset.py first.")
        return

    print("Uploading dataset and starting the fine-tuning job...")
    print("This might take a minute to initialize...")

    try:
        # Note: Depending on your API key type (AI Studio vs Google Cloud), 
        # API-based fine-tuning might be restricted. 
        # The recommended base model for tuning is usually gemini-1.5-flash-001-tuning
        # If this script fails, you can upload training_data.jsonl directly on aistudio.google.com!
        
        # We use a placeholder logic to upload/create tuning job using the new SDK
        # This uses the standard SDK method for creating a tuned model.
        
        # Step 1: Upload the file to the File API
        print(f"Uploading {dataset_file} to Google...")
        uploaded_file = client.files.upload(file=dataset_file)
        print(f"Uploaded as: {uploaded_file.uri}")
        
        # Step 2: Start tuning job
        print("Starting tuning job. This will take several hours to complete on Google's servers.")
        tuned_model = client.tunings.tune(
            base_model="models/gemini-1.5-flash-001-tuning",
            training_dataset=uploaded_file,
            config=types.TuningConfig(
                display_name="custom-gf-bot",
                epoch_count=3,
                batch_size=4,
                learning_rate=0.001,
            )
        )
        
        print("\n=======================================================")
        print("SUCCESS! Tuning job submitted.")
        print(f"Model ID: {tuned_model.name}")
        print("State: TUNING_IN_PROGRESS")
        print("\nIMPORTANT: Training will take a few hours. ")
        print("You can check its status on https://aistudio.google.com/app/tuned_models")
        print(f"Once it is finished, update process_chat.py to use '{tuned_model.name}' instead of 'gemini-3.5-flash'")
        print("=======================================================\n")
        
    except Exception as e:
        print("\n[API Error]: It looks like your API key doesn't allow automated tuning via the script.")
        print(f"Error details: {e}")
        print("\n--- MANUAL INSTRUCTIONS ---")
        print("Don't worry! You can do it manually in 2 minutes:")
        print("1. Go to https://aistudio.google.com/")
        print("2. Click 'Tuned Models' on the left menu, then 'Create Tuned Model'.")
        print("3. Click 'Import', and upload your 'training_data.jsonl' file.")
        print("4. Click 'Tune'.")
        print("5. Once finished, copy the new model name and put it in process_chat.py!")

if __name__ == "__main__":
    start_training()
