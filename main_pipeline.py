# main_pipeline.py

import asyncio
import logging
import os
import pandas as pd
import time
# Rate limiting removed - no delays or restrictions
import math
import sys

# Add the current directory to the Python path to ensure imports work
script_dir = os.path.dirname(__file__)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Import configurations and ASR processors
import config
from config import ASRModel
import sarvam_streaming_processor
import deepgram_streaming_processor

# Import GPT refinement scripts
GPT_MODULES_AVAILABLE = False
try:
    import GPT4_DEEPGRAM
    import GPT_SARVAM
    GPT_MODULES_AVAILABLE = True
except ImportError as e:
    logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    logger.warning(f"GPT refinement modules not available. GPT refinement functionality will be disabled. Error: {e}")
    logger.info("To enable GPT refinement, install missing dependencies: pip install num2words")

# Import metrics calculator
try:
    import metrics_calculator
except ImportError as e:
    logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    logger.critical(f"Failed to import metrics_calculator module. Ensure metrics_calculator.py is in the same directory. Error: {e}")
    sys.exit(1)

# Import new pipeline controller
try:
    from pipeline_controller import run_pipeline as run_new_pipeline
except ImportError as e:
    logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    logger.critical(f"Failed to import pipeline_controller module. Ensure pipeline_controller.py is in the same directory. Error: {e}")
    sys.exit(1)

# Setup logging for the main pipeline
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
# --- Configuration Flags ---
# Set these to True or False to control which parts of the pipeline run
DO_ASR = True         # Set to True to run Deepgram and Sarvam ASR processing
DO_REFINEMENT = False # Set to True to run GPT-based refinement on ASR outputs (UPDATED)
DO_METRICS = False  # Set to True to run metrics calculation (UPDATED)
# --- End Configuration Flags ---

# Rate limiting and delays removed - no restrictions
# Using optimal chunk durations for maximum performance
sarvam_chunk_duration = 50
deepgram_chunk_duration = 50

# Update config values so all modules use the correct chunk size
config.SARVAM_CHUNK_DURATION_MS_TARGET = sarvam_chunk_duration
config.DEEPGRAM_CHUNK_DURATION_MS = deepgram_chunk_duration

# --- Define expected ASR & Refinement output file names ---
DEEPGRAM_ASR_OUTPUT_FILE = "deepgram_transcriptions.xlsx" # Output from deepgram_streaming_processor
SARVAM_ASR_OUTPUT_FILE = "sarvam_output_metrics.xlsx"     # Output from sarvam_streaming_processor

DEEPGRAM_REFINED_OUTPUT_FILE = "GPT4_REFINED_DEEPGRAM_TRANSCRIPTIONS.xlsx" # Output from GPT4_DEEPGRAM
SARVAM_REFINED_OUTPUT_FILE = "GPT4O_REFINED_SARVAM_TRANSCRIPTIONS.xlsx" # Output from GPT_SARVAM

# --- Define Metrics Output File Names (NEW) ---
DEEPGRAM_METRICS_REPORT_FILE = "deepgram_metrics_report.xlsx"
SARVAM_METRICS_REPORT_FILE = "sarvam_metrics_report.xlsx"

# Rate limiting removed - no delays or restrictions

# --- Main Pipeline Logic ---
async def run_pipeline():
    """
    Main function to orchestrate the streaming ASR, GPT refinement, and metrics calculation pipeline.
    This is the legacy pipeline function. For new functionality, use the new pipeline controller.
    """
    logger.info("--- Starting Full ASR, Refinement, and Metrics Pipeline (Legacy Mode) ---")

    try:
        # Load the input Excel file
        input_excel_path = os.getenv("INPUT_EXCEL_PATH", "input.xlsx")
        if not os.path.exists(input_excel_path):
            logger.error(f"Input Excel file not found at '{input_excel_path}'. Please create it.")
            logger.info("A sample 'input.xlsx' with 'audio_file' and 'true_transcription' columns is required.")
            logger.info("Creating a dummy input.xlsx for demonstration purposes.")
            dummy_data = {
                'audio_file': [
                    'https://www2.cs.uic.edu/~i101/samples/Xukwi_-_An_Uncommon_Case.mp3',
                    'https://www.learningcontainer.com/wp-content/uploads/2020/02/Kalimba.mp3',
                    'https://file-examples.com/storage/fe2c918ee963c625883a936/2017/11/file_example_WAV_1MG.wav'
                ],
                'true_transcription': [
                    'this is a test for deepgram and sarvam.',
                    'the quick brown fox jumps over the lazy dog.',
                    'hello world, this is an audio file test.'
                ]
            }
            pd.DataFrame(dummy_data).to_excel(input_excel_path, index=False)
            logger.info(f"Dummy '{input_excel_path}' created. Please populate with actual audio URLs and true transcriptions.")
            # If dummy created, we might want to exit or allow user to populate
            return

        df_input = pd.read_excel(input_excel_path)
        logger.info(f"Loaded {len(df_input)} audio items from '{input_excel_path}'.")

        # Prepare audio items (assuming 'audio_file' and 'true_transcription' columns)
        audio_items = df_input.to_dict(orient='records')

        # Rate limiting removed - no delays or restrictions

        # Define ASR processors and their output files
        asr_processors = {
            ASRModel.DEEPGRAM: (deepgram_streaming_processor.run_deepgram_processor, DEEPGRAM_ASR_OUTPUT_FILE)
        }

        # --- ASR Processing Stage (Conditional) ---
        if DO_ASR:
            logger.info("\n--- STEP 1: Starting ASR Processing (Deepgram) ---") # Updated log message
            for model_name, (processor_func, output_file_name) in asr_processors.items():
                logger.info(f"Processing audio with {model_name.name} model...")
                try:
                    results = await processor_func(audio_items)

                    if results:
                        new_results_df = pd.DataFrame(results)

                        # Handle saving/appending results to Excel
                        if os.path.exists(output_file_name):
                            existing_df = pd.read_excel(output_file_name)
                            updated_df = pd.concat([existing_df, new_results_df], ignore_index=True)
                            updated_df.drop_duplicates(subset=['audio_file'], keep='last', inplace=True)
                            updated_df.to_excel(output_file_name, index=False)
                            logger.info(f"Appended and updated results to '{output_file_name}'. Total rows: {len(updated_df)}")
                        else:
                            new_results_df.to_excel(output_file_name, index=False)
                            logger.info(f"New output file '{output_file_name}' created. Total rows: {len(new_results_df)}")
                    else:
                        logger.info(f"No new results to save for {model_name.name} model.")

                except Exception as e:
                    logger.error(f"Error processing with {model_name.name}: {e}", exc_info=True)
            logger.info("\n--- ASR Processing Finished ---")
        else:
            logger.info("\n--- STEP 1: Skipping ASR Processing (DO_ASR is False) ---")
            if DO_REFINEMENT or DO_METRICS: # Check if refinement or metrics need ASR outputs
                logger.info("Proceeding to subsequent stages. Checking if ASR output files exist...")
                if not os.path.exists(DEEPGRAM_ASR_OUTPUT_FILE):
                    logger.warning(f"Deepgram ASR output file '{DEEPGRAM_ASR_OUTPUT_FILE}' not found. Deepgram refinement/metrics may fail.")
                if not os.path.exists(SARVAM_ASR_OUTPUT_FILE):
                    logger.warning(f"Sarvam ASR output file '{SARVAM_ASR_OUTPUT_FILE}' not found. Sarvam refinement/metrics may fail.") # This warning might still appear if Sarvam output is needed for refinement/metrics even if ASR is skipped.

        # --- GPT Refinement Stage (Conditional) ---
        if DO_REFINEMENT:
            if not GPT_MODULES_AVAILABLE:
                logger.warning("Skipping GPT refinement stage - GPT modules not available")
                logger.info("To enable GPT refinement, install missing dependencies: pip install num2words")
            else:
                logger.info("\n--- STEP 2: Starting GPT Refinement Process ---")

                # Deepgram Refinement
                logger.info("\n--- Running GPT4_DEEPGRAM refinement ---")
                os.environ["DEEPGRAM_INPUT_EXCEL_PATH"] = DEEPGRAM_ASR_OUTPUT_FILE # Input is ASR output
                os.environ["DEEPGRAM_OUTPUT_EXCEL_PATH"] = DEEPGRAM_REFINED_OUTPUT_FILE # Output is refined Deepgram
                try:
                    await GPT4_DEEPGRAM.main()
                    logger.info("GPT4_DEEPGRAM refinement completed successfully.")
                except Exception as e:
                    logger.error(f"GPT4_DEEPGRAM refinement failed: {e}", exc_info=True)
                    pass

                # Sarvam Refinement
                logger.info("\n--- Running GPT_SARVAM refinement ---")
                os.environ["SARVAM_INPUT_EXCEL_PATH"] = SARVAM_ASR_OUTPUT_FILE # Input is ASR output
                os.environ["SARVAM_OUTPUT_EXCEL_PATH"] = SARVAM_REFINED_OUTPUT_FILE # Output is refined Sarvam
                try:
                    # Ensure SARVAM_ASR_OUTPUT_FILE exists if Sarvam refinement is expected to run
                    if os.path.exists(os.environ["SARVAM_INPUT_EXCEL_PATH"]):
                        await GPT_SARVAM.main()
                        logger.info("GPT_SARVAM refinement completed successfully.")
                    else:
                        logger.warning(f"Skipping GPT_SARVAM refinement: Input ASR file '{os.environ['SARVAM_INPUT_EXCEL_PATH']}' not found.")
                except Exception as e:
                    logger.error(f"GPT_SARVAM refinement failed: {e}", exc_info=True)
                    pass

                logger.info("\n--- GPT Refinement Finished ---")
        else:
            logger.info("\n--- STEP 2: Skipping GPT Refinement Process (DO_REFINEMENT is False) ---")
            if DO_METRICS: # If metrics need refinement output but refinement skipped
                 logger.info("Proceeding to metrics calculation. Checking if refinement output files exist...")
                 if not os.path.exists(DEEPGRAM_REFINED_OUTPUT_FILE):
                     logger.warning(f"Deepgram refined output file '{DEEPGRAM_REFINED_OUTPUT_FILE}' not found. Deepgram metrics may be based on non-refined data or fail.")
                 if not os.path.exists(SARVAM_REFINED_OUTPUT_FILE):
                     logger.warning(f"Sarvam refined output file '{SARVAM_REFINED_OUTPUT_FILE}' not found. Sarvam metrics may be based on non-refined data or fail.")

        # --- Metrics Calculation Stage (NEW - Conditional) ---
        if DO_METRICS:
            logger.info("\n--- STEP 3: Starting Metrics Calculation Process ---")

            # Metrics for Deepgram
            logger.info("\n--- Calculating Metrics for Deepgram ---")
            if os.path.exists(DEEPGRAM_REFINED_OUTPUT_FILE):
                try:
                    df_deepgram_refined = pd.read_excel(DEEPGRAM_REFINED_OUTPUT_FILE)
                    await metrics_calculator.calculate_and_save_metrics(
                        df=df_deepgram_refined,
                        output_excel_path=DEEPGRAM_METRICS_REPORT_FILE,
                        ground_truth_col='standardized_true_transcription',
                        system_transcript_col='final_corrected_transcription'
                    )
                    logger.info(f"Metrics calculation for Deepgram completed successfully. Report saved to {DEEPGRAM_METRICS_REPORT_FILE}")
                except Exception as e:
                    logger.error(f"Metrics calculation for Deepgram failed: {e}", exc_info=True)
            else:
                logger.warning(f"Skipping Deepgram metrics: Refined output file '{DEEPGRAM_REFINED_OUTPUT_FILE}' not found.")

            # Metrics for Sarvam
            logger.info("\n--- Calculating Metrics for Sarvam ---")
            if os.path.exists(SARVAM_REFINED_OUTPUT_FILE):
                try:
                    df_sarvam_refined = pd.read_excel(SARVAM_REFINED_OUTPUT_FILE)
                    await metrics_calculator.calculate_and_save_metrics(
                        df=df_sarvam_refined,
                        output_excel_path=SARVAM_METRICS_REPORT_FILE,
                        ground_truth_col='standardized_true_transcription',
                        system_transcript_col='final_corrected_transcription'
                    )
                    logger.info(f"Metrics calculation for Sarvam completed successfully. Report saved to {SARVAM_METRICS_REPORT_FILE}")
                except Exception as e:
                    logger.error(f"Metrics calculation for Sarvam failed: {e}", exc_info=True)
            else:
                logger.warning(f"Skipping Sarvam metrics: Refined output file '{SARVAM_REFINED_OUTPUT_FILE}' not found.")

            logger.info("\n--- Metrics Calculation Finished ---")
        else:
            logger.info("\n--- STEP 3: Skipping Metrics Calculation Process (DO_METRICS is False) ---")

        logger.info("\n--- Full ASR, Refinement, and Metrics Pipeline Finished ---")

    except Exception as e:
        logger.critical(f"An unhandled error occurred in the main pipeline: {e}", exc_info=True)

async def run_new_pipeline_wrapper(
    input_file: str = None,
    models: list = None,
    enable_asr: bool = None,
    enable_refinement: bool = None,
    enable_metrics: bool = None,
    max_parallel_workers: int = None,
    batch_size: int = None,
    request_limit: int = None,
    request_limit_period: int = None,
    enable_resume: bool = None
):
    """
    Wrapper function to run the new pipeline with the updated structure.
    This provides a clean interface for the new functionality.
    """
    logger.info("=== Using New Pipeline Controller ===")
    
    # Convert string model names to ASRModel enums if needed
    if models and isinstance(models[0], str):
        model_enums = []
        for model_str in models:
            try:
                model_enums.append(ASRModel[model_str.upper()])
            except KeyError:
                logger.error(f"Unknown model: {model_str}")
                raise ValueError(f"Unknown model: {model_str}")
        models = model_enums
    
    return await run_new_pipeline(
        input_file=input_file,
        models=models,
        enable_asr=enable_asr,
        enable_refinement=enable_refinement,
        enable_metrics=enable_metrics,
        max_parallel_workers=max_parallel_workers,
        batch_size=batch_size,
        request_limit=request_limit,
        request_limit_period=request_limit_period,
        enable_resume=enable_resume
    )

if __name__ == "__main__":
    # --- Initialize main logging configuration if not already done by imported modules ---
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    try:
        # Use the legacy pipeline by default
        asyncio.run(run_pipeline())
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user.")
    except Exception as e:
        logger.critical(f"An error occurred during pipeline execution: {e}", exc_info=True)