import os
import pandas as pd
import asyncio
import openai
from dotenv import load_dotenv
import re
import logging
from tqdm.asyncio import tqdm
import time
from jiwer import wer # Import the WER calculation library
from num2words import num2words # Library for converting numbers to words
import random

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
try:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set.")
    client = openai.AsyncOpenAI(api_key=OPENAI_API_KEY)
except ValueError as e:
    logger.error(f"Error initializing OpenAI client: {e}")
    client = None # Set client to None if initialization fails

def remove_punctuation(text: str) -> str:
    """
    Removes common punctuation from a string.
    """
    if not text:
        return ""
    punctuation_pattern = r"[.,!?;:।\"()\[\]{}<>|/@#\$%^&*+=~`\\-]"
    return re.sub(punctuation_pattern, '', text).strip()


def convert_number_to_word(match):
    """Converts a matched digit to its English word form using num2words."""
    num_str = match.group(0)
    try:
        # Check if the number is part of a larger word (e.g., "iphone12", "model-3")
        # This prevents converting "12" in "iphone12" to "twelve"
        if match.start() > 0 and (match.string[match.start()-1].isalnum() or match.string[match.start()-1] in ['-']):
            return num_str # Don't convert if part of a word
        if match.end() < len(match.string) and (match.string[match.end()].isalnum() or match.string[match.end()] in ['-']):
            return num_str # Don't convert if part of a word
        
        return num2words(int(num_str))
    except ValueError:
        return num_str # Return original if not a valid integer (e.g., "3.14")
    except Exception as e:
        logger.warning(f"Error converting number '{num_str}' to word: {e}. Returning original.")
        return num_str

def apply_programmatic_standardizations(text: str) -> str:
    """
    Apply basic programmatic standardizations: remove punctuation, lowercasing, and number-to-word conversion.
    """
    if not text:
        return ""
    
    text = str(text)
    text = remove_punctuation(text) # First, remove punctuation
    text = text.lower() # Then, convert to lowercase

    # Convert isolated numbers to words (e.g., "10" to "ten")
    text = re.sub(r'\b\d+\b', convert_number_to_word, text)

    return text.strip() # Final strip to remove leading/trailing whitespace

def count_words(text: str) -> int:
    """Counts the number of words in a string, splitting by whitespace."""
    if not isinstance(text, str):
        return 0
    words = text.strip().split()
    return len(words)

# --- SINGLE LLM PROMPT FOR CORRECTION (UPDATED AS PER USER'S LATEST REQUESTS) ---
prompt_template_final_correction = f"""
You are a strict, conservative transcription corrector. Refine 'Current Transcription' (from 'predicted_transcription_sarvam') using 'Reference Transcription' (from 'true_transcription') for **STRICT phonetic and script correctness only**. Do NOT reorder words.

**CRITICAL RULES:**

* **EXACT WORD COUNT MANDATORY:** 'Final Corrected Transcription' MUST have the IDENTICAL word count as 'Current Transcription'. NEVER ADD or REMOVE words. Preserve words as-is if correction changes count. (e.g., "on the line line" remains "on the line line" if word count needs preservation).

* **NUMERICAL DIGIT TO WORD CONVERSION:** Convert numerical digits (e.g., '7', '4') into their corresponding word forms (e.g., 'seven', 'four'). For sequences like 'triple 7', ensure the number '7' becomes 'seven' while 'triple' remains as is (e.g., 'triple 7' becomes 'triple seven'). This rule takes precedence for numerical digits.

* **PHONETIC/SCRIPT CORRECTION ONLY:** Correct only direct misspellings, incorrect script (e.g., 'जॉब' as 'job'), or clear phonetic/transliteration errors, ONLY if phonetically near-identical (e.g., "apko" -> "aapko"). Do NOT change phonetically distinct words (e.g., 'जो' is NOT 'job').

* **PRESERVE MEANING & SCRIPT:** Do NOT change words if they alter core meaning or grammar. Preserve original script (e.g., English 'card' remains 'card', Hindi 'परेशानी' remains 'परेशानी') UNLESS it's a direct, phonetically similar transliteration error. Do NOT convert correctly spelled Hindi to Romanized Hindi.

* **NON-EMPTY OUTPUT:** If 'Current Transcription' contains recognizable words, you MUST produce a transcription (not an empty string).

Current Transcription: {{current_transcription_text}}
Reference Transcription: {{reference_transcription_text}}

Output only the final corrected transcription in small letters.
"""

async def call_llm(prompt: str, model: str = "gpt-4o", max_retries: int = 3) -> str:
    """
    Calls the OpenAI LLM with retries for transient errors.
    Ensures output is lowercased and has no surrounding quotes.
    """
    if not client:
        logger.error("OpenAI client not initialized. Cannot call LLM.")
        return ""

    for attempt in range(max_retries):
        try:
            chat_completion = await client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model=model,
                temperature=0.0 # Keep it deterministic for corrections
            )
            cleaned_output = chat_completion.choices[0].message.content.strip().lower().replace('"', '')
            return cleaned_output
        except openai.APITimeoutError:
            logger.warning(f"LLM call timed out (attempt {attempt + 1}/{max_retries}). Retrying immediately...")
        except openai.APIStatusError as e:
            logger.error(f"OpenAI API error: {e.status_code} - {e.response.text}")
            if e.status_code == 429: # Rate limit
                            logger.warning(f"Rate limit hit (attempt {attempt + 1}/{max_retries}). Retrying immediately...")
            else: # Other API errors are likely unrecoverable with retries
                logger.error(f"Unrecoverable API error: {e.status_code}. Breaking retry loop.")
                break
        except Exception as e:
            logger.error(f"An unexpected error occurred during LLM call (attempt {attempt + 1}/{max_retries}): {e}")
            break
    logger.error("Failed to get LLM response after multiple retries.")
    return ""

def calculate_single_wer(reference: str, hypothesis: str) -> float:
    """
    Calculates WER for a single pair of strings, handling empty strings robustly.
    Inputs are expected to be pre-processed (e.g., lowercased and stripped).
    """
    reference = str(reference).strip()
    hypothesis = str(hypothesis).strip()

    if not reference and not hypothesis:
        return 0.0 # Both empty, perfect match
    elif not reference: # Reference is empty, hypothesis is not -> all insertions, 100% error
        return 1.0
    elif not hypothesis: # Hypothesis is empty, reference is not -> all deletions, 100% error
        return 1.0
    else:
        # Both are non-empty, safe to call jiwer.wer
        return wer(reference, hypothesis)


def jumble_sentence(sentence):
    """
    Jumbles the words in a sentence after cleaning it.
    Converts to lowercase and removes punctuation before jumbling.
    """
    if not isinstance(sentence, str):
        return ""
    
    # Remove punctuation and convert to lowercase
    cleaned_sentence = re.sub(r'[^\w\s]', '', sentence).lower()
    words = cleaned_sentence.split()
    random.shuffle(words)
    return " ".join(words)


async def post_process_transcriptions(df: pd.DataFrame, output_excel_path: str) -> pd.DataFrame:
    """
    Orchestrates the post-processing of transcriptions:
    1. Programmatically standardizes true_transcription.
    2. Programmatically preprocesses deepgram_transcription (lowercasing, fixes, punctuation removal).
    3. Generates jumbled reference for LLM.
    4. Corrects deepgram_transcription using a single LLM call based on original true_transcription.
    5. Applies punctuation removal to final_corrected_transcription.
    6. Calculates WERs.
    7. Adds word count metrics.
    """
    if 'true_transcription' not in df.columns or 'deepgram_transcription' not in df.columns:
        logger.error("DataFrame must contain 'true_transcription' and 'deepgram_transcription' columns.")
        return df

    # Step 1: Programmatically standardize 'true_transcription'
    logger.info("Starting programmatic standardization of 'true_transcription' column (includes punctuation removal)...")
    df['standardized_true_transcription'] = df['true_transcription'].apply(
        lambda x: apply_programmatic_standardizations(str(x) if pd.notna(x) else "")
    )
    logger.info("Finished programmatic standardization of 'true_transcription'.")

    # Step 2: Programmatically preprocess 'deepgram_transcription' (lowercasing + general fixes + punctuation removal)
    # This prepares deepgram_transcription for both LLM input and WER comparison
    logger.info("Applying programmatic fixes to 'deepgram_transcription' (lowercasing, general fixes, and punctuation removal)...")
    df['deepgram_transcription_preprocessed'] = df['deepgram_transcription'].apply(
        lambda x: apply_programmatic_standardizations(str(x) if pd.notna(x) else "")
    )
    logger.info("Finished programmatic fixes for 'deepgram_transcription'.")

    # Step 3: Generate jumbled reference for LLM
    logger.info("Generating jumbled reference sentences for LLM input...")
    df['jumbled_reference'] = df['true_transcription'].apply(jumble_sentence)
    logger.info("Finished generating jumbled reference sentences.")


    # Step 4: Call LLM once for 'final_corrected_transcription'
    logger.info("Starting LLM-based correction of 'deepgram_transcription'...")
    correction_tasks = []
    for _, row in df.iterrows():
        # Pass original Deepgram and JUMBLED reference transcripts to LLM
        # The LLM prompt expects original deepgram_transcription (which might still have punctuation)
        # and the jumbled_reference (which is already punctuation-free and lowercased by jumble_sentence)
        deepgram_transcript_for_llm = str(row['deepgram_transcription']) if pd.notna(row['deepgram_transcription']) else ""
        jumbled_reference_text = str(row['jumbled_reference']) if pd.notna(row['jumbled_reference']) else ""
        
        # If deepgram_transcription is empty, directly set final_corrected_transcription to empty
        if not deepgram_transcript_for_llm.strip(): # Check for effectively empty string
            correction_tasks.append(asyncio.sleep(0.001, result="")) # Append a task that resolves to an empty string immediately
        else:
            prompt = prompt_template_final_correction.format(
                current_transcription_text=deepgram_transcript_for_llm,
                reference_transcription_text=jumbled_reference_text # Use the jumbled reference here
            )
            correction_tasks.append(call_llm(prompt))
    
    corrected_transcriptions = await tqdm.gather(*correction_tasks, desc="Correcting Deepgram Transcriptions")
    df['final_corrected_transcription'] = corrected_transcriptions
    logger.info("Finished LLM-based correction of 'deepgram_transcription'.")

    # Step 5: Apply punctuation removal to 'final_corrected_transcription'
    logger.info("Applying punctuation removal to 'final_corrected_transcription'...")
    df['final_corrected_transcription'] = df['final_corrected_transcription'].apply(remove_punctuation)
    logger.info("Finished applying punctuation removal to 'final_corrected_transcription'.")


    # Step 6: Calculate WERs
    logger.info("Calculating WERs...")
    df['WER_True_vs_Deepgram'] = df.apply(
        lambda row: calculate_single_wer(row['standardized_true_transcription'], row['deepgram_transcription_preprocessed']), axis=1
    )
    df['WER_True_vs_Corrected'] = df.apply(
        lambda row: calculate_single_wer(row['standardized_true_transcription'], row['final_corrected_transcription']), axis=1
    )
    df['WER_Deepgram_vs_Corrected'] = df.apply(
        lambda row: calculate_single_wer(row['deepgram_transcription_preprocessed'], row['final_corrected_transcription']), axis=1
    )
    logger.info("Finished calculating WERs.")

    # Step 7: Add word count metrics
    logger.info("Calculating word counts...")
    df['deepgram_word_count'] = df['deepgram_transcription_preprocessed'].apply(count_words)
    df['corrected_word_count'] = df['final_corrected_transcription'].apply(count_words)
    df['true_word_count'] = df['standardized_true_transcription'].apply(count_words) # Adding true word count as well
    logger.info("Finished calculating word counts.")

    # Drop temporary preprocessed column
    df.drop(columns=['deepgram_transcription_preprocessed'], inplace=True)

    # Save results to Excel
    try:
        df.to_excel(output_excel_path, index=False)
        logger.info(f"Results saved to '{output_excel_path}'.")
    except Exception as e:
        logger.error(f"Error saving results to '{output_excel_path}': {e}")
    
    return df

async def main():
    input_excel_file = os.getenv("DEEPGRAM_INPUT_EXCEL_PATH", "deepgram_output_metrics.xlsx")
    output_excel_file = os.getenv("DEEPGRAM_OUTPUT_EXCEL_PATH", "GPT4_REFINED_DEEPGRAM_TRANSCRIPTIONS.xlsx")

    logger.info("Starting Deepgram Post-Processing...")

    # Load data from Excel
    try:
        df = pd.read_excel(input_excel_file)
        logger.info(f"Successfully loaded data from '{input_excel_file}'.")
    except FileNotFoundError:
        logger.error(f"Error: Input file '{input_excel_file}' not found. Please ensure the file exists and is in the correct directory.")
        return # Exit if the file is not found
    except Exception as e:
        logger.error(f"Error loading Excel file '{input_excel_file}': {e}")
        return # Exit if there's an error loading the Excel file

    # Call the post-processing function
    final_df = await post_process_transcriptions(df.copy(), output_excel_file)
    
    # Display final results in console
    print(f"\nFinal DataFrame after post-processing (results saved to {output_excel_file}):")
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000) # Adjust for wider terminal display
    print(final_df[[
        'audio_file',
        'true_transcription',
        'standardized_true_transcription',
        'jumbled_reference', # Added for visibility
        'deepgram_transcription',
        'final_corrected_transcription',
 #       'WER_True_vs_Deepgram',
        'WER_True_vs_Corrected',
        'WER_Deepgram_vs_Corrected'
    ]].to_string())
    logger.info("Main execution finished.")

if __name__ == "__main__":
    # Ensure you have an .env file with OPENAI_API_KEY="sk-..."
    # And an input Excel file named 'deepgram_output_metrics.xlsx' in the same directory
    asyncio.run(main())
