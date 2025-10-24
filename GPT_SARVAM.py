import pandas as pd
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os
from tqdm.asyncio import tqdm
import logging
import re
from jiwer import wer
import unicodedata
from num2words import num2words
import random

# --- Setup Logging --- 
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Global Configuration Constants ---
MAX_GPT_RETRIES = 3              # Max retries for GPT-4o API calls
# Rate limiting and delays removed - no restrictions
GPT_CONCURRENT_LIMIT = 5         # Limit for concurrent GPT-4o API calls
# --- End Global Configuration Constants ---

# Load environment variables (for OpenAI API key)
load_dotenv()
client = AsyncOpenAI()

# --- File Paths and Column Names ---
INPUT_EXCEL_PATH = "sarvam_output_metrics.xlsx"
OUTPUT_EXCEL_PATH = "GPT4O_REFINED_SARVAM_TRANSCRIPTIONS.xlsx"

TRUE_TRANSCRIPTION_COLUMN = 'true_transcription'
PREDICTED_SARVAM_TRANSCRIPTION_COLUMN = "predicted_transcription_sarvam"

# Output columns from GPT-4o refinements
STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN = "standardized_true_transcription"
REFINED_PREDICTED_SARVAM_COLUMN = "refined_predicted_sarvam_gpt4o" # Reintroduced for first LLM pass
FINAL_CORRECTED_TRANSCRIPTION_COLUMN = "final_corrected_transcription"

# Columns for WER
WER_SARVAM_VS_TRUE_COLUMN = "wer_sarvam_vs_true"
WER_REFINED_PREDICTED_SARVAM_VS_TRUE_COLUMN = "wer_refined_predicted_sarvam_vs_true" # Reintroduced
WER_FINAL_CORRECTED_VS_TRUE_COLUMN = "wer_final_corrected_vs_true"
WER_SARVAM_VS_CORRECTED_COLUMN = "wer_sarvam_vs_corrected"

def remove_punctuation(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"[.,!?;:।\"()\[\]{}<>|/@#\$%^&*+=~`\\\-]", '', text).strip()
# --- GPT-4o Prompt Templates ---
# Prompt 1: For general refinement of predicted transcription (NEW/Reintroduced)
prompt_template_general_refinement = f"""
You are a transcription refinement assistant. Your task is to clean and standardize transcriptions.

**CRITICAL RULE: If the input transcription is truly empty or consists only of whitespace/punctuation without any recognizable words, return an empty string. Otherwise, you MUST always attempt to provide a meaningful transcription; DO NOT return an empty string if there are recognizable words.**

Here are the rules for refinement:

- Use Hindi words in Devanagari script (e.g., "नहीं", "क्या", "हां")
- Use English words in Latin script (e.g., "no", "hello", "madam", "payment")
- Preserve meaningful mixed-language (Hinglish) phrases as-is.
- If a word is written in Devanagari but sounds like a common English word (e.g., "मैडम", "पेमेंट", "फोन"), convert it to its English form ("madam", "payment", "phone").
- Only convert scripts when pronunciation clearly suggests the word is English.

Return only the cleaned transcription.

{{transcription_text}}
"""

# Prompt 2: For phonetic correction to create the final_corrected_transcription (Existing)
prompt_template_phonetic_correction = f"""

You are a strict, conservative transcription corrector. Refine 'Current Transcription' (from 'predicted_transcription_sarvam') using words from the 'Reference Transcription' (which is a **jumbled list of the true words** for this segment) for **STRICT phonetic and script correctness only**. Do NOT reorder words in the 'Current Transcription'.
**CRITICAL RULES:**
* **EXACT WORD COUNT MANDATORY:** 'Final Corrected Transcription' MUST have the IDENTICAL word count as 'Current Transcription'. NEVER ADD or REMOVE words. Preserve words as-is if correction changes count. (e.g., "on the line line" remains "on the line line" if word count needs preservation).
* **NUMERICAL DIGIT TO WORD CONVERSION:** Convert numerical digits (e.g., '7', '4') into their corresponding word forms (e.g., 'seven', 'four'). For sequences like 'triple 7', ensure the number '7' becomes 'seven' while 'triple' remains as is (e.g., 'triple 7' becomes 'triple seven'). This rule takes precedence for numerical digits.
* **PHONETIC/SCRIPT CORRECTION ONLY (Word-Level Matching):**
* Iterate through each word in the `Current Transcription` one by one, preserving its original position.
* For each `Current Transcription` word, attempt to find the **best 100% phonetic or script-based match** from the `Reference Transcription` list.
* **Prioritization for Matching:**
1. Prefer an **exact string match**.
2. If no exact match, then prioritize words that are "phonetically near-identical" or clear transliteration errors (e.g., "apko" -> "aapko", "eate" -> "eat", "ise" -> "ice").
* **Do NOT change phonetically distinct words** (e.g.,'बताओ' should NOT be changed to 'बताय' , 'no no madam' should NOT be changed to 'no no no', 'मैं हिंसा में हूं' should NOT be changed to 'मैं interest में हूं',  'जो' is NOT 'job'; 'sun' is NOT 'son').
* **Consumption Rule:** Once a word from the `Reference Transcription` is used to correct a `Current Transcription` word, it is considered "consumed" and **cannot be used again** for another word in the `Current Transcription`. This ensures each word in the jumbled `Reference Transcription` can be used at most once for correction.
* If no suitable match is found in the `Reference Transcription` for a `Current Transcription` word, leave the `Current Transcription` word unchanged in its original position.

* **PRESERVE MEANING & SCRIPT:** Do NOT change words if they alter core meaning or grammar. Preserve original script (e.g., English 'card' remains 'card', Hindi 'परेशानी' remains 'परेशानी') UNLESS it's a direct, phonetically similar transliteration error. Do NOT convert correctly spelled Hindi to Romanized Hindi.
* **NON-EMPTY OUTPUT:** If 'Current Transcription' contains recognizable words, you MUST produce a transcription (not an empty string).
Current Transcription: {{current_transcription_text}}
Reference Transcription: {{reference_transcription_text}} (Note: This is a Python list of jumbled words, e.g., `['eat', 'daily', 'i', 'creams', 'ice']`)
Output only the final corrected transcription in small letters.

"""
# --- Helper Functions ---

def remove_punctuation(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"[.,!?;:।\"()\[\]{}<>|/@#\$%^&*+=~`\\\-]", '', text).strip()

def apply_programmatic_standardizations(text: str) -> str:
    """
    Applies programmatic standardizations to a transcription string.
    Includes number-to-word conversion (English), general cleanup, and lowercasing.
    Designed to preserve Devanagari characters and matras.
    """
    if pd.isna(text) or not str(text).strip():
        return ""

    text = str(text)

    # 1. Unicode Normalization (important for Devanagari character consistency)
    text = unicodedata.normalize('NFKC', text)

    # 2. Convert English numbers to words
    def num_to_word_replacer(match):
        num_str = match.group(0)
        try:
            return num2words(int(num_str))
        except ValueError:
            return num_str

    # Regex to find numbers and replace them with words (only whole numbers)
    text = re.sub(r'\b\d+\b', num_to_word_replacer, text)

    text = re.sub(r'[,.?!;:`"(){}<>\[\]/\\|=+*&^%$#@~]', '', text)

    # 4. Normalize whitespace: replace multiple spaces with single space, then strip leading/trailing spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # 5. Lowercase the entire string (will affect English words, not Devanagari)
    text = text.lower()

    return text


async def call_llm_refinement(
    index: int,
    current_transcription: str,
    prompt_template: str,
    semaphore: asyncio.Semaphore,
    description: str,
    reference_transcription: str = None # Optional for the second prompt
) -> str:
    """
    Refines a single transcription using the GPT-4o API with retry logic and concurrency control.
    """
    cleaned_current_input = str(current_transcription).strip()
    cleaned_reference_input = str(reference_transcription).strip() if reference_transcription is not None else ""

    if not cleaned_current_input:
        logger.debug(f"Skipping GPT-4o refinement for row {index} ({description}) due to empty or whitespace-only current transcription input. Returning empty string.")
        return ""

    if reference_transcription is not None:
        prompt = prompt_template.format(
            transcription_text=cleaned_current_input, # For general refinement this is just transcription
            current_transcription_text=cleaned_current_input, # For phonetic correction
            reference_transcription_text=cleaned_reference_input # For phonetic correction
        )
    else:
        prompt = prompt_template.format(transcription_text=cleaned_current_input) # For general refinement


    retries = 0
    async with semaphore:
        while retries < MAX_GPT_RETRIES:
            try:
                response = await client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": "You are a transcription corrector. Respond only with the corrected transcription."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0, 
                )
                corrected_text = response.choices[0].message.content.strip()
                logger.debug(f"Successfully refined {description} transcription for row {index}.")

                if not corrected_text and cleaned_current_input:
                    logger.warning(f"Row {index} ({description}): GPT returned empty string for non-empty input. Falling back to cleaned current input: '{cleaned_current_input}'")
                    return cleaned_current_input

                return corrected_text
            except Exception as e:
                retries += 1
                logger.warning(f"Error refining {description} transcription for row {index} (attempt {retries}/{MAX_GPT_RETRIES}): {e}")
                # Rate limiting and delays removed - no restrictions
                if retries >= MAX_GPT_RETRIES:
                    logger.error(f"Failed to refine {description} transcription for row {index} after {MAX_GPT_RETRIES} attempts: {e}. Returning original cleaned input as a last resort.")
                    return cleaned_current_input


def calculate_wer_score(reference: str, hypothesis: str) -> float:
    """
    Calculates the Word Error Rate (WER) between a reference and a hypothesis.
    Normalizes strings for WER calculation by lowercasing and splitting by whitespace.
    """
    reference = str(reference).strip().lower() if not pd.isna(reference) else ""
    hypothesis = str(hypothesis).strip().lower() if not pd.isna(hypothesis) else ""

    ref_words = reference.split()
    hyp_words = hypothesis.split()

    if not ref_words and not hyp_words:
        return 0.0
    elif not ref_words:
        return 1.0
    elif not hyp_words:
        return 1.0
    else:
        return wer([reference], [hypothesis])


def count_words(text: str) -> int:
    """Counts the number of words in a string, splitting by whitespace."""
    if not isinstance(text, str):
        return 0
    words = text.strip().split()
    return len(words)

async def process_sarvam_transcriptions_with_gpt4o(input_excel_path: str = INPUT_EXCEL_PATH,
                                                 output_excel_path: str = OUTPUT_EXCEL_PATH):
    """
    Main function to process ASR transcriptions with a two-step GPT-4o refinement process.
    """
    logger.info(f"Starting processing with input: '{input_excel_path}', output: '{output_excel_path}'")

    if not os.path.exists(input_excel_path):
        logger.error(f"Input file '{input_excel_path}' not found. Please ensure ASR output exists.")
        logger.info("A sample 'sarvam_output_metrics.xlsx' with 'audio_file', 'true_transcription', 'predicted_transcription_sarvam' columns is required.")

        # Create a dummy DataFrame if the file is missing for demonstration/testing purposes
        print(f"\n--- WARNING: Input file '{input_excel_path}' not found. Creating a dummy file for demonstration. ---")
        dummy_data = {
            'audio_file': ['audio_1.wav', 'audio_2.wav', 'audio_3.wav', 'audio_4.wav', 'audio_5.wav'],
            'true_transcription': [
                'नमस्ते मैं आपकी क्या मदद कर सकता हूं?',
                'हाँ मुझे एक जॉब चाहिए।',
                'मेरा नाम अमित है।',
                'थैंक यू बाय।',
                'मैं इसमें इंटरेस्टेड नहीं हूं।',
            ],
            'predicted_transcription_sarvam': [
                'नमस्ते मे आपकी क्या मदत कर सकता हूं?',
                'या मुझे एक जोब चाहिए।',
                'मेरा नेम अमित हे।',
                'थैंक्स यू बाय।',
                'आई एम नॉट इंटरेस्टेड।',
            ]
        }
        full_df = pd.DataFrame(dummy_data)
        full_df.to_excel(input_excel_path, index=False)
        logger.info(f"Dummy input file '{input_excel_path}' created.")
        return pd.DataFrame()
    else:
        try:
            full_df = pd.read_excel(input_excel_path)
        except Exception as e:
            logger.error(f"Error loading input Excel file '{input_excel_path}': {e}")
            return pd.DataFrame()

    required_columns = [TRUE_TRANSCRIPTION_COLUMN, PREDICTED_SARVAM_TRANSCRIPTION_COLUMN]
    for col in required_columns:
        if col not in full_df.columns:
            logger.error(f"Required column '{col}' not found in '{input_excel_path}'.")
            logger.error("Please ensure the input Excel file contains all necessary columns.")
            return pd.DataFrame()

    # Define all output columns that will be managed and initialized
    output_cols_managed = [
        STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN,
        REFINED_PREDICTED_SARVAM_COLUMN, # Output of first LLM pass
        FINAL_CORRECTED_TRANSCRIPTION_COLUMN, # Output of second LLM pass
        WER_SARVAM_VS_TRUE_COLUMN,
        WER_REFINED_PREDICTED_SARVAM_VS_TRUE_COLUMN,
        WER_FINAL_CORRECTED_VS_TRUE_COLUMN,
        WER_SARVAM_VS_CORRECTED_COLUMN
    ]

    for col in output_cols_managed:
        if col not in full_df.columns:
            full_df[col] = pd.NA

    # Temporary column for pre-LLM standardized predicted transcription (input to first LLM)
    _PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL = '_pre_llm_standardized_predicted_sarvam_transcription'
    full_df[_PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL] = pd.NA

    # --- Load Existing Data for Resumption ---
    if os.path.exists(output_excel_path):
        try:
            df_out_existing = pd.read_excel(output_excel_path)
            cols_to_load_from_existing = ['audio_file'] + [col for col in output_cols_managed if col in df_out_existing.columns]

            if len(cols_to_load_from_existing) > 1:
                # Create a mapping of existing columns to avoid conflicts
                existing_cols_mapping = {}
                for col in output_cols_managed:
                    if col in df_out_existing.columns:
                        existing_cols_mapping[col] = f"{col}_existing"
                
                # Rename existing columns to avoid conflicts
                df_out_existing_renamed = df_out_existing[cols_to_load_from_existing].copy()
                for col, new_name in existing_cols_mapping.items():
                    df_out_existing_renamed = df_out_existing_renamed.rename(columns={col: new_name})
                
                # Merge with renamed columns
                full_df = pd.merge(full_df, df_out_existing_renamed, on='audio_file', how='left')
                
                # Update columns with existing data where available
                for col in output_cols_managed:
                    existing_col_name = f"{col}_existing"
                    if existing_col_name in full_df.columns:
                        # Fill NaN values in original column with existing data
                        full_df[col] = full_df[col].fillna(full_df[existing_col_name])
                        # Drop the temporary existing column
                        full_df.drop(columns=[existing_col_name], inplace=True)
                
                logger.info(f"Successfully loaded and merged existing data from '{output_excel_path}'.")
            else:
                logger.info(f"Existing output file '{output_excel_path}' found, but no relevant output columns to resume. Starting all processing fresh.")
        except Exception as e:
            logger.warning(f"Could not load or merge existing output file '{output_excel_path}': {e}. Starting from scratch.")
    else:
        logger.info(f"Output file '{output_excel_path}' not found. All rows will be processed.")

    # --- Step 0: Apply Programmatic Standardizations (Deterministic Pre-processing) ---
    logger.info("Applying programmatic standardizations to both predicted and true transcriptions...")
    for idx in tqdm(full_df.index, desc="Applying Standardizations"):
        original_predicted_sarvam = full_df.loc[idx, PREDICTED_SARVAM_TRANSCRIPTION_COLUMN]
        full_df.loc[idx, _PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL] = apply_programmatic_standardizations(original_predicted_sarvam)

        original_true_transcription = full_df.loc[idx, TRUE_TRANSCRIPTION_COLUMN]
        full_df.loc[idx, STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN] = apply_programmatic_standardizations(original_true_transcription)
    logger.info("Programmatic standardizations complete.")


    # --- Step 1: First LLM Pass (General Refinement - Populates REFINED_PREDICTED_SARVAM_COLUMN) ---
    # Process only if REFINED_PREDICTED_SARVAM_COLUMN is NA or empty, and input is not empty
    df_to_process_first_llm = full_df[
        (full_df[REFINED_PREDICTED_SARVAM_COLUMN].isna() | (full_df[REFINED_PREDICTED_SARVAM_COLUMN] == '')) &
        (~full_df[_PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL].isna() & (full_df[_PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL] != ''))
    ].copy()
    logger.info(f"Rows remaining for first LLM pass (General Refinement): {len(df_to_process_first_llm)}")

    if not df_to_process_first_llm.empty:
        total_to_process_first_llm = len(df_to_process_first_llm)
        logger.info(f"Starting first LLM pass for {total_to_process_first_llm} entries...")
        semaphore = asyncio.Semaphore(GPT_CONCURRENT_LIMIT)
        tasks_first_llm = []
        original_indices_first_llm = df_to_process_first_llm.index.tolist()

        for idx in original_indices_first_llm:
            transcription_input = str(full_df.loc[idx, _PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL])
            tasks_first_llm.append(
                call_llm_refinement(idx, transcription_input, prompt_template_general_refinement, semaphore, "general_refinement")
            )
        refined_results_first_llm = await tqdm.gather(
            *tasks_first_llm, total=total_to_process_first_llm, desc="LLM Pass 1 (General Refinement)"
        )

        for original_idx, refined_text in zip(original_indices_first_llm, refined_results_first_llm):
            full_df.loc[original_idx, REFINED_PREDICTED_SARVAM_COLUMN] = refined_text
    else:
        logger.info("All rows for first LLM pass (General Refinement) already complete or no valid input.")

    # --- Step 1.5: Ensure REFINED_PREDICTED_SARVAM_COLUMN is empty if original input was empty ---
    logger.info("Ensuring refined_predicted_sarvam_gpt4o is empty if original input was empty...")
    for idx in full_df.index:
        if pd.isna(full_df.loc[idx, _PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL]) or not str(full_df.loc[idx, _PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL]).strip():
            full_df.loc[idx, REFINED_PREDICTED_SARVAM_COLUMN] = ""
            logger.debug(f"Row {idx}: Original input empty, setting '{REFINED_PREDICTED_SARVAM_COLUMN}' to empty.")
    logger.info("First LLM output consistency check complete.")


    # --- Step 2: Second LLM Pass (Phonetic Correction - Populates FINAL_CORRECTED_TRANSCRIPTION_COLUMN) ---
    # Process only if FINAL_CORRECTED_TRANSCRIPTION_COLUMN is NA or empty, AND REFINED_PREDICTED_SARVAM_COLUMN is not empty
    df_to_process_second_llm = full_df[
        (full_df[FINAL_CORRECTED_TRANSCRIPTION_COLUMN].isna() | (full_df[FINAL_CORRECTED_TRANSCRIPTION_COLUMN] == '')) &
        (~full_df[REFINED_PREDICTED_SARVAM_COLUMN].isna() & (full_df[REFINED_PREDICTED_SARVAM_COLUMN] != ''))
    ].copy()
    logger.info(f"Rows remaining for second LLM pass (Phonetic Correction): {len(df_to_process_second_llm)}")

    if not df_to_process_second_llm.empty:
        total_to_process_second_llm = len(df_to_process_second_llm)
        logger.info(f"Starting second LLM pass for {total_to_process_second_llm} entries...")
        semaphore = asyncio.Semaphore(GPT_CONCURRENT_LIMIT)
        tasks_second_llm = []
        original_indices_second_llm = df_to_process_second_llm.index.tolist()

        for idx in original_indices_second_llm:
            current_transcription_input = str(full_df.loc[idx, REFINED_PREDICTED_SARVAM_COLUMN])
            reference_transcription_input = str(full_df.loc[idx, STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN])
            tasks_second_llm.append(
                call_llm_refinement(idx, current_transcription_input, prompt_template_phonetic_correction,
                                    semaphore, "phonetic_correction", reference_transcription_input)
            )
        corrected_results_second_llm = await tqdm.gather(
            *tasks_second_llm, total=total_to_process_second_llm, desc="LLM Pass 2 (Phonetic Correction)"
        )

        for original_idx, corrected_text in zip(original_indices_second_llm, corrected_results_second_llm):
            full_df.loc[original_idx, FINAL_CORRECTED_TRANSCRIPTION_COLUMN] = corrected_text
    else:
        logger.info("All rows for second LLM pass (Phonetic Correction) already complete or no valid input.")
    
    # --- Step 2.5: Ensure FINAL_CORRECTED_TRANSCRIPTION_COLUMN is empty if REFINED_PREDICTED_SARVAM_COLUMN was empty ---
    logger.info("Ensuring final_corrected_transcription is empty if refined_predicted_sarvam_gpt4o was empty...")
    for idx in full_df.index:
        if pd.isna(full_df.loc[idx, REFINED_PREDICTED_SARVAM_COLUMN]) or not str(full_df.loc[idx, REFINED_PREDICTED_SARVAM_COLUMN]).strip():
            full_df.loc[idx, FINAL_CORRECTED_TRANSCRIPTION_COLUMN] = ""
            logger.debug(f"Row {idx}: Refined Sarvam empty, setting '{FINAL_CORRECTED_TRANSCRIPTION_COLUMN}' to empty.")
    logger.info("Second LLM output consistency check complete.")

    # --- Step 3: Calculate WERs ---
    logger.info("Calculating WERs...")
    full_df[WER_SARVAM_VS_TRUE_COLUMN] = full_df.apply(
        lambda row: calculate_wer_score(row[STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN], row[_PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL]), axis=1
    )
    full_df[WER_REFINED_PREDICTED_SARVAM_VS_TRUE_COLUMN] = full_df.apply(
        lambda row: calculate_wer_score(row[STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN], row[REFINED_PREDICTED_SARVAM_COLUMN]), axis=1
    )
    full_df[WER_FINAL_CORRECTED_VS_TRUE_COLUMN] = full_df.apply(
        lambda row: calculate_wer_score(row[STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN], row[FINAL_CORRECTED_TRANSCRIPTION_COLUMN]), axis=1
    )
    full_df[WER_SARVAM_VS_CORRECTED_COLUMN] = full_df.apply(
        lambda row: calculate_wer_score(row[_PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL], row[FINAL_CORRECTED_TRANSCRIPTION_COLUMN]), axis=1
    )
    logger.info("Finished calculating WERs.")

    # --- Step 4: Add word count metrics ---
    logger.info("Calculating word counts...")
    full_df['true_word_count'] = full_df[STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN].apply(count_words)
    full_df['sarvam_word_count'] = full_df[PREDICTED_SARVAM_TRANSCRIPTION_COLUMN].apply(count_words) # Original Sarvam word count
    full_df['refined_sarvam_word_count'] = full_df[REFINED_PREDICTED_SARVAM_COLUMN].apply(count_words) # Word count after first LLM pass
    full_df['corrected_word_count'] = full_df[FINAL_CORRECTED_TRANSCRIPTION_COLUMN].apply(count_words) # Word count after second LLM pass
    logger.info("Finished calculating word counts.")

    # Drop temporary preprocessed column
    full_df.drop(columns=[_PRE_LLM_STANDARDIZED_PREDICTED_SARVAM_COL], inplace=True)

    # Reorder columns for final output for better readability
    final_output_columns = [
        'audio_file',
        TRUE_TRANSCRIPTION_COLUMN,
        STANDARDIZED_TRUE_TRANSCRIPTION_COLUMN,
        PREDICTED_SARVAM_TRANSCRIPTION_COLUMN,
        REFINED_PREDICTED_SARVAM_COLUMN, # Include the refined intermediate result
        FINAL_CORRECTED_TRANSCRIPTION_COLUMN,
        WER_FINAL_CORRECTED_VS_TRUE_COLUMN,
        WER_SARVAM_VS_CORRECTED_COLUMN
    ]

    # Ensure all columns exist before reordering
    for col in final_output_columns:
        if col not in full_df.columns:
            full_df[col] = pd.NA

    full_df = full_df[final_output_columns]

    # Save results to Excel
    try:
        full_df.to_excel(output_excel_path, index=False)
        logger.info(f"Results saved to '{output_excel_path}'.")
    except Exception as e:
        logger.error(f"Error saving results to '{output_excel_path}': {e}")
    
    return full_df

def jumble_sentence(sentence):
    """
    Splits a sentence into words, removes punctuation, converts to lowercase,
    and then shuffles the words randomly.

    Args:
        sentence (str): The input string representing a small sentence.

    Returns:
        list: A list of words from the input sentence, jumbled in a random order.
    """
    cleaned_sentence = re.sub(r'[^\w\s]', '', str(sentence)).lower()
    words = cleaned_sentence.split()
    random.shuffle(words)
    return words

async def main():
    logger.info("Starting Sarvam Post-Processing with two-step LLM refinement.")

    final_df = await process_sarvam_transcriptions_with_gpt4o()
    
    if not final_df.empty:
        print(f"\nFinal DataFrame after post-processing (results saved to {OUTPUT_EXCEL_PATH}):")
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        print(final_df.to_string())
    logger.info("Main execution finished.")

if __name__ == "__main__":
    asyncio.run(main())