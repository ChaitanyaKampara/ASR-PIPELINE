import pandas as pd
import os
import json
import time
from dotenv import load_dotenv
from jiwer import wer, cer
from openai import AsyncOpenAI
from tqdm import tqdm
from requests.exceptions import RequestException
import re
import logging
import asyncio
from tqdm.asyncio import tqdm_asyncio

# Configure logging for the metrics module
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables once at module level.
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Initialize OpenAI client. It will be None if API key is missing.
client = AsyncOpenAI(api_key=api_key) if api_key else None
if not api_key:
    logger.warning("OPENAI_API_KEY not found in environment variables. Semantic metrics using OpenAI will not be available.")


async def get_semantic_metrics(gt: str, hyp: str, max_retries: int = 3):
    """
    Calls an LLM (specifically GPT-4o) to get semantic evaluation scores
    (Meaning Coverage Score, Meaning Completeness Score, Meaning Distortion Score, Meaning Specificity Score).
    Handles API errors and JSON parsing issues with retries.
    """
    if not client:
        logger.debug("OpenAI client not initialized. Skipping semantic metrics calculation.")
        return 0.0, 0.0, 0.0, 0.0

    if not gt or not hyp:
        return 0.0, 0.0, 0.0, 0.0

    prompt = f"""
Evaluate the transcription quality of the Hypothesis against the Ground Truth.
Provide four scores:
- MCS (Meaning Coverage Score): How much of the Ground Truth's meaning is covered by the Hypothesis (0-1).
- MCR (Meaning Completeness Score): How complete is the Hypothesis's meaning given the Ground Truth (0-1).
- MDS (Meaning Distortion Score): How much meaning distortion is present in the Hypothesis compared to Ground Truth (0-1, lower is better).
- MSS (Meaning Specificity Score): How specific is the Hypothesis's meaning compared to Ground Truth (0-1).

Respond with JSON like:
{{
  "mcs": float between 0 and 1,
  "mcr": float between 0 and 1,
  "mss": float between 0 and 1,
  "mds": float between 0 and 1
}}

Only return the JSON object. No explanation, no markdown code block for the JSON.

Ground Truth:
\"\"\"{gt}\"\"\"

Hypothesis:
\"\"\"{hyp}\"\"\"
"""

    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            content = response.choices[0].message.content.strip()

            if content.startswith("```") and content.endswith("```"):
                content = "\n".join(content.splitlines()[1:-1]).strip()
            if content.lower().startswith("json"):
                content = content[4:].strip()
            content = content.strip("`\n ")

            json_data = json.loads(content)

            return (
                round(float(json_data.get("mcs", 0.0)), 2),
                round(float(json_data.get("mcr", 0.0)), 2),
                round(float(json_data.get("mds", 0.0)), 2),
                round(float(json_data.get("mss", 0.0)), 2),
            )
        except json.JSONDecodeError:
            logger.warning(f" [LLM Metrics] JSON parse error on attempt {attempt+1}. Response was:\n{content}")
        except (RequestException, Exception) as e:
            logger.warning(f" [LLM Metrics] LLM Error on attempt {attempt+1}: {e}")
        # Rate limiting and delays removed - no restrictions
    
    logger.error(f" [LLM Metrics] Failed to get semantic metrics after {max_retries} attempts for GT: '{gt}', Hyp: '{hyp}'")
    return 0.0, 0.0, 0.0, 0.0

async def compute_all_metrics_for_pair(gt: str, hyp: str):
    """
    Computes standard ASR metrics (WER, CER) and calls `get_semantic_metrics`
    for semantic scores for a single ground truth-hypothesis pair.
    """
    gt_str = str(gt).strip()
    hyp_str = str(hyp).strip()

    wer_score = None
    cer_score = None

    if not gt_str and not hyp_str:
        wer_score = 0.0
        cer_score = 0.0
    elif gt_str and not hyp_str:
        wer_score = 1.0
        cer_score = 1.0
    else:
        try:
            wer_score = round(wer(gt_str, hyp_str), 2)
            cer_score = round(cer(gt_str, hyp_str), 2)
        except ValueError as e:
            logger.error(f"WER/CER calculation error: {e} for GT='{gt_str}', HYP='{hyp_str}'")
            wer_score, cer_score = None, None

    mcs, mcr, mds, mss = 0.0, 0.0, 0.0, 0.0
    
    # Do not attempt semantic metrics if the hypothesis is an error message
    if not (hyp_str.startswith("Refinement Error:") or 
            hyp_str.startswith("DOWNLOAD_FAILED") or 
            hyp_str.startswith("ERROR:") or
            hyp_str.startswith("please provide the transcription text you would like converted into devanagari script") or # From new prompt
            hyp_str.startswith("कृपाया मुझे ट्रांसक्रिप्शन प्रदान करें ताकि मैं इसे देवनागरी लिपि में परिवर्तित कर सकूं")): # From new prompt
        mcs, mcr, mds, mss = await get_semantic_metrics(gt_str, hyp_str)
    else:
        logger.debug(f"Skipping semantic metrics for error hypothesis: {hyp_str[:50]}...")
    
    return wer_score, cer_score, mcs, mcr, mds, mss

def clean_hypothesis_for_metrics(text: str) -> str:
    """
    Cleans a hypothesis string for metric calculation by replacing specific
    problematic or incomplete patterns with an empty string.
    This helps in preventing "hallucinated" WER/CER scores for effectively empty
    transcriptions.
    """
    cleaned_text = str(text).strip()

    problematic_patterns = [
        # Robust patterns for the specific full phrases you mentioned
        r"^\s*" + re.escape("Please provide the transcription text you would like converted into Devanagari script.") + r"\s*.*$",
        r"^\s*" + re.escape("कृपाया मुझे ट्रांसक्रिप्शन प्रदान करें ताकि मैं इसे देवनागरी लिपि में परिवर्तित कर सकूं।") + r"\s*.*$",
        # Existing patterns for partial or general errors
        r"^Please pro\b.*",  # Matches "Please pro" followed by anything (e.g., "Please provide")
        r"^कृपाया मुझी ट्र\b.*", # Matches "कृपाया मुझी ट्र" followed by anything
        r"^Refinement Error:.*",  # Explicit error from refinement module
        r"^DOWNLOAD_FAILED.*",    # Explicit download error from streaming module
        r"^ERROR:.*",             # General error message from streaming module
        r"^\s*$",                 # String is empty or just whitespace
    ]

    for pattern in problematic_patterns:
        if re.match(pattern, cleaned_text, re.IGNORECASE):
            logger.debug(f"Replacing problematic hypothesis '{cleaned_text[:50]}...' with empty string for metrics.")
            return "" # Treat as empty if it matches a problematic pattern

    return cleaned_text

async def calculate_and_save_metrics(
    df: pd.DataFrame,
    output_excel_path: str,
    ground_truth_col: str,
    system_transcript_col: str,
) -> pd.DataFrame:
    """
    Main function to compute ASR evaluation metrics (WER, CER, semantic scores)
    from a Pandas DataFrame and save the results to an Excel file.
    """
    logger.info(f"Metrics Script: Computing metrics for DataFrame. Output will be saved to {output_excel_path}")
    logger.info(f"Using Ground Truth column: '{ground_truth_col}'")
    logger.info(f"Using System Transcription column: '{system_transcript_col}'")

    if system_transcript_col not in df.columns:
        logger.error(f"Error: Required column '{system_transcript_col}' not found in DataFrame.")
        return pd.DataFrame()
    if ground_truth_col not in df.columns:
        logger.error(f"Error: Required column '{ground_truth_col}' not found in DataFrame.")
        return pd.DataFrame()

    # Ensure relevant columns are string type and fill NA
    df[system_transcript_col] = df[system_transcript_col].fillna('').astype(str)
    df[ground_truth_col] = df[ground_truth_col].fillna('').astype(str)
    if 'audio_file' in df.columns:
        df['audio_file'] = df['audio_file'].fillna('').astype(str)


    df_for_metrics_computation = df.copy()
    
    metric_cols_to_add = ["WER", "CER", "MCS", "MCR", "MDS", "MSS"]
    # These performance metric columns will be picked from the input DF if available
    performance_metric_cols = [
        "overall_processing_latency_sec",
        "avg_deepgram_chunk_latency_sec",
        "avg_ttfb_sec",
        "transcriptions_per_sec",
        "first_chunk_delay_sec" # Added this one as it's in deepgram output
    ]
    
    for col in metric_cols_to_add + performance_metric_cols:
        if col not in df_for_metrics_computation.columns:
            df_for_metrics_computation[col] = pd.NA

    df_to_process = pd.DataFrame() # Initialize empty
    processed_count = 0

    if os.path.exists(output_excel_path):
        try:
            df_existing_metrics = pd.read_excel(output_excel_path)
            df_existing_metrics.columns = df_existing_metrics.columns.str.strip()

            # Identify common columns for merging, always include 'audio_file' if available
            common_merge_cols = [col for col in ['audio_file', ground_truth_col, system_transcript_col] if col in df.columns and col in df_existing_metrics.columns]
            
            if common_merge_cols:
                # Merge the input DF with the existing metrics DF
                df_merged_for_resume = pd.merge(df, df_existing_metrics, on=common_merge_cols, how='left', suffixes=('', '_old'))

                # Condition to re-process: if any metric column is NA, or if the system transcript changed
                condition_to_process = df_merged_for_resume[metric_cols_to_add].isna().any(axis=1)

                # Additionally, check if the system_transcript_col has changed from the _old version
                if f'{system_transcript_col}_old' in df_merged_for_resume.columns:
                    condition_to_process = condition_to_process | \
                                           (df_merged_for_resume[system_transcript_col] != df_merged_for_resume[f'{system_transcript_col}_old'])

                df_to_process = df_merged_for_resume[condition_to_process].copy()
                processed_count = len(df_merged_for_resume) - len(df_to_process)

                logger.info(f"Resuming metrics computation. Found {processed_count} already processed entries in '{output_excel_path}'.")
                if df_to_process.empty:
                    logger.info("No new or updated rows to process for metrics. Outputting existing data.")
                    # Reconstruct the final DF by dropping old columns and ensuring original order
                    df_final = df_merged_for_resume.loc[:, ~df_merged_for_resume.columns.str.endswith('_old')]
                    
                    # Remove any existing AVERAGE row before recalculating and re-appending
                    if 'audio_file' in df_final.columns:
                        df_final = df_final[df_final['audio_file'].astype(str).str.lower() != 'average'].reset_index(drop=True)
                    
                    # Calculate and append average row
                    all_avg_data = df_final[metric_cols_to_add + performance_metric_cols].apply(pd.to_numeric, errors='coerce').mean(skipna=True).to_dict()
                    all_avg_data['audio_file'] = "AVERAGE"
                    df_final_with_avg = pd.concat([df_final, pd.DataFrame([all_avg_data])], ignore_index=True)
                    df_final_with_avg.to_excel(output_excel_path, index=False)
                    return df_final_with_avg
                
                logger.info(f"Processing {len(df_to_process)} new/updated rows for metrics...")

            else:
                logger.warning(f"No common columns for robust resume in '{output_excel_path}'. Starting from scratch.")
                df_to_process = df.copy()
        except Exception as e:
            logger.error(f"Error loading existing metrics from '{output_excel_path}' or merging: {e}. Starting from scratch.")
            df_to_process = df.copy()
    else:
        df_to_process = df.copy()
        logger.info(f"Processing {len(df)} rows for metrics...")

    tasks = []
    # Use index from df_to_process to update original_df later
    for idx in df_to_process.index:
        gt_text = df_to_process.loc[idx, ground_truth_col]
        hyp_text = df_to_process.loc[idx, system_transcript_col]
        
        # Clean the hypothesis string before passing to metric computation
        cleaned_hyp_text = clean_hypothesis_for_metrics(hyp_text)
        tasks.append(compute_all_metrics_for_pair(gt_text, cleaned_hyp_text))

    if tasks:
        computed_metrics = await tqdm_asyncio.gather(*tasks, desc="Computing metrics")
        metrics_df_for_update = pd.DataFrame(computed_metrics, columns=metric_cols_to_add)
        
        # Update df_for_metrics_computation with computed metrics
        # Use .loc with the index of df_to_process to correctly assign values back
        df_for_metrics_computation.loc[df_to_process.index, metric_cols_to_add] = metrics_df_for_update.values
    else:
        logger.info("No rows to compute metrics for.")


    df_final_output = df_for_metrics_computation.copy()
    
    # Drop any temporary _old columns from the merge if they exist
    df_final_output = df_final_output.loc[:, ~df_final_output.columns.str.endswith('_old')]
    
    # Remove any existing AVERAGE row before recalculating and re-appending
    if 'audio_file' in df_final_output.columns:
        df_final_output = df_final_output[df_final_output['audio_file'].astype(str).str.lower() != 'average'].reset_index(drop=True)

    # Calculate and append overall average row
    all_avg_data = df_final_output[metric_cols_to_add + performance_metric_cols].apply(pd.to_numeric, errors='coerce').mean(skipna=True).to_dict()
    all_avg_data['audio_file'] = "AVERAGE" # Mark this row as the average
    
    # Fill other non-numeric columns in the average row with "AVERAGE"
    for col in df_final_output.columns:
        if col not in all_avg_data and col != 'audio_file':
            all_avg_data[col] = "AVERAGE"
    
    df_final_with_avg = pd.concat([df_final_output, pd.DataFrame([all_avg_data])], ignore_index=True)

    try:
        df_final_with_avg.to_excel(output_excel_path, index=False)
        logger.info(f"Metrics computed and saved to: {output_excel_path}")

        logger.info("\n--- Overall Batch Performance Metrics (Console Summary) ---")
        logger.info(f"WER (Word Error Rate): {all_avg_data.get('WER', 'N/A'):.2f}")
        logger.info(f"CER (Character Error Rate): {all_avg_data.get('CER', 'N/A'):.2f}")
        logger.info(f"MCS (Meaning Coverage Score): {all_avg_data.get('MCS', 'N/A'):.2f}")
        logger.info(f"MCR (Meaning Completeness Score): {all_avg_data.get('MCR', 'N/A'):.2f}")
        logger.info(f"MDS (Meaning Distortion Score): {all_avg_data.get('MDS', 'N/A'):.2f}")
        logger.info(f"MSS (Meaning Specificity Score): {all_avg_data.get('MSS', 'N/A'):.2f}")
        
        # Safely get and format performance metrics
        overall_latency = all_avg_data.get('overall_processing_latency_sec')
        logger.info(f"Overall Processing Latency (sec): {overall_latency:.2f}" if pd.notna(overall_latency) else "Overall Processing Latency (sec): N/A")
        
        avg_chunk_latency_col_name = None
        if 'avg_deepgram_chunk_latency_sec' in all_avg_data and pd.notna(all_avg_data['avg_deepgram_chunk_latency_sec']):
            avg_chunk_latency_col_name = 'avg_deepgram_chunk_latency_sec'
        elif 'avg_model_chunk_latency_sec' in all_avg_data and pd.notna(all_avg_data['avg_model_chunk_latency_sec']):
            avg_chunk_latency_col_name = 'avg_model_chunk_latency_sec'

        if avg_chunk_latency_col_name:
            logger.info(f"Average Model Chunk Latency (sec): {all_avg_data[avg_chunk_latency_col_name]:.4f}")
        else:
            logger.info("Average Model Chunk Latency (sec): N/A")

        avg_ttfb = all_avg_data.get('avg_ttfb_sec')
        logger.info(f"Average TTFB (sec): {avg_ttfb:.4f}" if pd.notna(avg_ttfb) else "Average TTFB (sec): N/A")
        
        tps = all_avg_data.get('transcriptions_per_sec')
        logger.info(f"Transcriptions Per Second: {tps:.2f}" if pd.notna(tps) else "Transcriptions Per Second: N/A")
        logger.info("-----------------------------------------------------")

    except Exception as e:
        logger.error(f"Error saving metrics to Excel: {e}")
    
    return df_final_with_avg

# The __name__ == "__main__" block is removed as this file will now be imported
# and its functions called by main_pipeline.py.
