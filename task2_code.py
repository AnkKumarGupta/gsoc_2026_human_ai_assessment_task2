# !pip install -q google-genai jiwer Pillow pandas

import os
import re
import string
import pandas as pd
import jiwer
import google.genai as genai
from PIL import Image
from dotenv import load_dotenv

Image.MAX_IMAGE_PIXELS = None

try:
    load_dotenv()
    API_KEY = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(API_KEY)
except:
    API_KEY = "GEMINI_API_KEY"
    client = genai.Client(api_key=API_KEY)


def normalize_text(text):
    """
    Standardizes text for fair evaluation.
    Removes punctuation and normalizes spacing.
    """
    text = str(text).replace('\n', ' ').replace('\r', '')
    text = re.sub(r'[^a-zA-Z0-9\sñÑ]', '', text.lower())
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def process_historical_document(image_path):
    """
    Uses a Chain-of-Thought prompt to isolate layout before transcribing.
    Includes anti-truncation instructions.
    """
    img = Image.open(image_path)

    pipeline_prompt = """
    You are a meticulous paleographer transcribing early modern Spanish handwritten manuscripts.
    Your task is to transcribe ONLY the main historical text. DO NOT summarize, translate, or truncate. You must transcribe every single word until the end of the page.

    CRITICAL LAYOUT RULES (Read Carefully):
    1. EXCLUDE modern archival reference numbers, faint marginalia, and tiny archival notes added later at the very top margins (e.g., "Año 1744 == 2º // Nº 35...").
    2. DO INCLUDE the formal title, primary header, or starting invocation of the document itself.

    CRITICAL TRANSCRIPTION RULES:
    1. 'u' and 'v' are used interchangeably. Predict the correct modern spelling.
    2. 'f' and 's' are used interchangeably (long s). Predict the correct letter.
    3. Accents are inconsistent. Ignore all accents EXCEPT for 'ñ'.
    4. Expand abbreviations with horizontal "caps" naturally (e.g., capped 'q' becomes 'que').
    5. Leave line-end split words exactly as they appear at line breaks.
    6. Old spelling 'ç' should ALWAYS be transcribed as modern 'z'.

    First, write a brief [LAYOUT ANALYSIS] identifying where the actual document begins.
    Then, provide the exact transcription under [TRANSCRIPTION].
    """

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=[pipeline_prompt, img]
    )
    raw_output = response.text.strip()

    try:
        transcription_part = re.split(r'\[TRANSCRIPTION\]', raw_output, flags=re.IGNORECASE)[1].strip()
        return transcription_part
    except IndexError:
        return raw_output

def evaluate_performance(reference_text, hypothesis_text):
    """Calculates CER and WER on normalized strings."""
    ref_norm = normalize_text(reference_text)
    hyp_norm = normalize_text(hypothesis_text)

    if not ref_norm or not hyp_norm:
        return 1.0, 1.0

    cer = jiwer.cer(ref_norm, hyp_norm)
    wer = jiwer.wer(ref_norm, hyp_norm)
    return cer, wer

# Configuration
images_dir = "/mnt/c/users/ankku/downloads/specific_dataset_HW/images"
csv_path = "/mnt/c/users/ankku/downloads/specific_dataset_HW/transcriptions.csv"
output_txt_dir = "/mnt/c/users/ankku/downloads/output_transcriptions_handwritten"
os.makedirs(output_txt_dir, exist_ok=True)

# Loads the ground truth dataset
test_df = pd.read_csv(csv_path)
num_documents = len(test_df)

total_cer, total_wer = 0.0, 0.0

print(f"Evaluating {num_documents} handwritten test images...\n")
print("=" * 100)

for index, row in test_df.iterrows():
    img_filename = row['file_name']
    img_path = os.path.join(images_dir, img_filename)

    print(f"Processing: {img_filename}")

    # Checks if image actually exists before processing
    if not os.path.exists(img_path):
        print(f"--> [ERROR] Image {img_filename} not found in directory. Skipping.")
        continue

    # Extracts ground truth from the CSV row
    ground_truth = str(row['text'])

    if not ground_truth.strip() or ground_truth.lower() == 'nan':
        print(f"--> [ERROR] Ground truth extraction failed or is empty. Skipping.")
        continue

    # Runs VLM Pipeline
    predicted_transcription = process_historical_document(img_path)

    # Saves output to .txt file
    base_name = os.path.splitext(img_filename)[0]
    txt_save_path = os.path.join(output_txt_dir, f"{base_name}_prediction.txt")
    with open(txt_save_path, "w", encoding="utf-8") as f:
        f.write(predicted_transcription)

    # Evaluation
    cer, wer = evaluate_performance(ground_truth, predicted_transcription)

    total_cer += cer
    total_wer += wer

    # Formats side-by-side truncated console output
    gt_preview = normalize_text(ground_truth)[:100]
    pred_preview = normalize_text(predicted_transcription)[:100]

    print(f"Ground Truth : {gt_preview}...")
    print(f"Gemini VLM   : {pred_preview}... | CER: {cer:.4f}")
    print("-" * 100)

# --- Aggregated Result ---
if num_documents > 0:
    avg_cer = total_cer / num_documents
    avg_wer = total_wer / num_documents

    print(f"\nAll line-wise transcripts saved successfully to: {output_txt_dir}")
    print("\nFINAL VLM PIPELINE METRICS (HANDWRITTEN TEST)")
    print("| Aggregated Result                  | Avg CER | Avg WER |")
    print("|---------------------------------|---------|---------|")
    print(f"| Gemini 2.5-Flash (CoT Prompting)| {avg_cer:.4f}  | {avg_wer:.4f}  |")