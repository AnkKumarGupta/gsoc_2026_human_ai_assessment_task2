# GSoC 2026 Human AI Assessment: RenAIssance Project

**Project Title:** End-to-end handwritten text recognition for early modern Spanish documents with LLM or Vision-Language Model pipeline creation.

## Task 2: Text Recognition of Handwritten Sources

This repository contains the solution and experimental methodology for Task 2 of the GSoC 2026 assessment. The objective is to accurately transcribe degraded, 17th–19th century Spanish handwritten manuscripts using a unified Large Language/Vision-Language Model pipeline.

---

## Ground Truth Data Preparation (`dataset_preparation.py`)

Before evaluating the AI models, it was critical to construct a pristine, 1:1 ground truth dataset. Such that it has an image and corresponding complete transcription.

The dataset preparation was executed via an automated script that:
* **Parsed Transcriptions:** Extracted text from the provided `.docx` files, programmatically ignoring transcriber metadata (e.g., the `NOTES:` sections) and capturing only the strings following the `PDF p1` markers.
* **Structured the Dataset:** Aligned the first page of each handwritten `.pdf` (converted to high-resolution images) with its corresponding exact transcription.
* **Consolidated to CSV:** Packaged the aligned data into a clean `transcriptions.csv` within the `specific_dataset_HW` directory, allowing for rapid, iterable batch evaluation without redundant document parsing.
* **Manual Verification:** The API was producing error for high quality images (large image size), so had to compress some of the images.

---

## Final Architecture: Pure VLM with Chain-of-Thought (CoT)

The solution implements a **Pure Vision-Language Model (VLM) Pipeline** powered by the `gemini-2.5-flash` API. The VLM acts as an end-to-end Handwritten Document Recognition (HDR) system, handling spatial layout analysis, optical character decoding, and linguistic paleographic correction in a single, highly engineered forward pass.

---

## The Engineering Journey: Iterations & Findings

Building this pipeline required overcoming the inherent limitations of zero-shot, general-purpose VLMs when applied to specialized historical domains.

### Iteration 1: Zero-Shot General Extraction
* **Approach:** Passed the images to the VLM with a simple prompt asking for a transcription.
* **Result:** High Character Error Rate (CER ~ 0.2). 
* **Failure Point:** **Layout Bleed and Markdown Hallucination.** The model could not distinguish between the main historical text and the modern archival numbers/stamps at the top of the pages. It transcribed everything, often injecting modern markdown (`**`) into the output, which penalized the exact-match CER metrics.

### Iteration 2: JSON Structuring and Rule Injection
* **Approach:** Injected the specific dataset rules (e.g., 'ç' to 'z', 'u'/'v' interchangeability) into the prompt and forced the model to output strict JSON to separate layout analysis from the transcription.
* **Result:** Slight improvement, but introduced new failure modes.
* **Failure Point:** **General Language Priors.** General VLMs are heavily biased toward modern language. When encountering an ambiguous 17th-century ink stroke, the model would occasionally "hallucinate" a modern Spanish word that made contextual sense rather than strictly transcribing the archaic spelling. 

### Iteration 3 (Final): Chain-of-Thought (CoT) Prompt Straitjacketing
* **Approach:** Abandoned strict JSON (which sometimes caused decoding errors) in favor of a Chain-of-Thought prompt. The model was instructed to explicitly write out a `[LAYOUT ANALYSIS]` block to ground its spatial awareness *before* generating the `[TRANSCRIPTION]`. Crucially, "anti-truncation" and "mindless typewriter" constraints were added to force character-by-character fidelity over semantic guessing.
* **Final Result:** The CoT isolation allowed the VLM to effectively filter out marginalia and drastically reduced modern-word hallucinations, achieving a highly competitive zero-shot baseline.

---

## Results and Performance Analysis

The final pipeline was evaluated on the handwritten test set. The results demonstrate the viability of using instruction-tuned VLMs for complex paleography, establishing a strong baseline for future fine-tuning.

### Final Pipeline Metrics
| Aggregated Result                  | Avg CER | Avg WER |
|------------------------------------|---------|---------|
| Gemini 2.5-Flash (CoT Prompting)   | **0.1527** | **0.3469** |

Achieving a ~15.2% CER using a zero-shot API on uncropped, dense 17th-century manuscripts is a highly robust baseline. 

### Performance Breakdown

**The Successes (CER < 0.14):**
On documents with standard layouts, the VLM excelled at applying the complex historical rule sets.
* *PT3279.146.342 – 1857_page_1.jpg:* CER: **0.1338**
* *ES.28079.AHN.INQUISICIÓN,1667,Exp.12_page_1:* CER: **0.1366**
* **Analysis:** The model successfully expanded horizontal "caps" into their proper abbreviations, managed the long 's' (ſ), and accurately normalized 'ç' to 'z'.

**The Bottlenecks (CER > 0.18):**
* *ES.28079.AHN.INQUISICIÓN (Specific lines):* * **Analysis:** The highest error concentrations occurred where the historical cursive was heavily stylized or damaged by ink bleed-through. In these instances, the zero-shot model reaches its absolute ceiling. Without specialized fine-tuning on this specific scribal hand, the model relies on linguistic guesswork, inflating the Word Error Rate (WER).

---

## Evaluation Metrics: CER, WER, and Normalization

To rigorously evaluate transcription accuracy, this pipeline utilizes **Character Error Rate (CER)** and **Word Error Rate (WER)** based on the Levenshtein distance.

**The Normalization Strategy (Critical for HTR):**
Historical documents lack standardized punctuation. A 17th-century scribe might use a colon where a modern reader expects a comma, or break a word across a line with an equals sign (`=`) instead of a hyphen. 

If evaluated raw, a model that perfectly transcribes the text but misses an archaic comma will be heavily penalized. To ensure the metrics grade the model's actual *paleographic text recognition*, a strict normalization function was applied. This function strips all punctuation, special characters, and newlines from *both* the Ground Truth and the Prediction prior to evaluation, ensuring a fair, mathematically rigorous comparison of the characters themselves.

---

## Limitations & Proposed Summer Project Transition

* **The Zero-Shot Ceiling:** While the Gemini 2.5-Flash API proves that VLMs can manage layout and rule-following, a ~15% CER indicates the limit of general-purpose models. 
* **API Reliance:** Cloud APIs are subject to rate limits, network timeouts (500 Internal Errors), and privacy concerns when handling unreleased archival data.

---

## How to Run the Code

### Prerequisites
* Python 3.10+
* A valid Gemini API Key (`GEMINI_API_KEY`)

### Setup
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
3. Either Create a .env file and enter `GEMINI_API_KEY=API_KEY` or Enter the valid gemini api key in the code file `task2_code.py` for variable `API_KEY` and update the paths of dataset in configuration in code file.
4. Run the code file `task2_code.py`.