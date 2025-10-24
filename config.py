import os
from dotenv import load_dotenv
from enum import Enum
from typing import List

load_dotenv()

class ASRModel(Enum):
    SARVAM = "sarvam"
    DEEPGRAM = "deepgram"

class ProcessingStage(Enum):
    ASR = "asr"
    REFINEMENT = "refinement"
    METRICS = "metrics"
# Rate limiting and delays removed - no restrictions

# Pipeline Configuration
MAX_PARALLEL_WORKERS = int(os.getenv("MAX_PARALLEL_WORKERS", "1"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "10"))
# Rate limiting removed - no delays or restrictions

# Processing Flags
ENABLE_ASR = os.getenv("ENABLE_ASR", "true").lower() == "true"
ENABLE_REFINEMENT = os.getenv("ENABLE_REFINEMENT", "false").lower() == "true"
ENABLE_METRICS = os.getenv("ENABLE_METRICS", "false").lower() == "true"

# Resume Configuration
ENABLE_RESUME = os.getenv("ENABLE_RESUME", "true").lower() == "true"
RESUME_CHECK_COLUMNS = ["audio_file"]  

# Timeout and Retry Configuration
RECEIVE_TIMEOUT = 45
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
# Rate limiting and delays removed - no restrictions

# Sarvam Configuration
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
SARVAM_CHUNK_DURATION_MS_TARGET = int(os.getenv("SARVAM_CHUNK_DURATION_MS_TARGET", "600"))
SARVAM_LANGUAGE_CODE = os.getenv("SARVAM_LANGUAGE_CODE", "hi-IN")
SARVAM_ENABLE_WORD_TIMESTAMPS = os.getenv("SARVAM_ENABLE_WORD_TIMESTAMPS", "false").lower() == "true"
SARVAM_MODEL = "saarika:v2.5"

# Deepgram Configuration
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
DEEPGRAM_CHUNK_DURATION_MS = int(os.getenv("DEEPGRAM_CHUNK_DURATION_MS", "50"))
DEEPGRAM_TARGET_SAMPLE_RATE = 16000
DEEPGRAM_MIN_CHUNK_DURATION = 0 # allowed 
DEEPGRAM_MAX_RETRIES = 5  # -> translating
# Rate limiting and delays removed - no restrictions 
DEEPGRAM_DOWNLOAD_TIMEOUT = 30
DEEPGRAM_DOWNLOAD_RETRIES = 3 # -> downloading
DEEPGRAM_LANGUAGE = os.getenv("DEEPGRAM_LANGUAGE", "hi")
DEEPGRAM_MODEL = "nova-2"
DEEPGRAM_TARGET_DBFS = -20
DEEPGRAM_TRIM_SILENCE = True
DEEPGRAM_SMART_FORMATTING = os.getenv("DEEPGRAM_SMART_FORMATTING", "true").lower() == "true"
VAD_THRESHOLD = 0.3  # A lower value (e.g., 0.3) increases sensitivity and can help reduce TTFB.
# File Paths
INPUT_EXCEL_FILE = os.getenv("INPUT_EXCEL_FILE", "input.xlsx")
SARVAM_OUTPUT_EXCEL_FILE = "sarvam_output_metrics.xlsx"
DEEPGRAM_OUTPUT_EXCEL_FILE = "deepgram_output_metrics.xlsx"

# Refinement Output Files
DEEPGRAM_REFINED_OUTPUT_FILE = "GPT4_REFINED_DEEPGRAM_TRANSCRIPTIONS.xlsx"
SARVAM_REFINED_OUTPUT_FILE = "GPT4O_REFINED_SARVAM_TRANSCRIPTIONS.xlsx"

# Metrics Output Files
DEEPGRAM_METRICS_REPORT_FILE = "deepgram_metrics_report.xlsx"
SARVAM_METRICS_REPORT_FILE = "sarvam_metrics_report.xlsx"

# Column Mappings
COLUMN_MAPPINGS = {
    ASRModel.DEEPGRAM: {
        "ground_truth": "true_transcription",
        "system_transcript": "deepgram_transcription",
        "refined_transcript": "final_corrected_transcription"
    },
    ASRModel.SARVAM: {
        "ground_truth": "true_transcription", 
        "system_transcript": "sarvam_transcription",
        "refined_transcript": "final_corrected_transcription"
    }
}
