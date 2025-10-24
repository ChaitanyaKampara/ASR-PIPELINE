import os
import json
import time
import threading
import tempfile
import pandas as pd
import soundfile as sf
import aiohttp
from dotenv import load_dotenv
import websocket
from websocket import create_connection, WebSocketTimeoutException
from datetime import datetime
import re # <-- Import the regular expression module

# Load environment variables
load_dotenv()
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

# Configuration settings
config = {
    "deepgram_language": "hi",
    "deepgram_model": "nova-2",
    "deepgram_smart_formatting": True,
    "target_sample_rate": 16000
}

INPUT_XLSX = "input.xlsx"
OUTPUT_XLSX = "output_results.xlsx"
CHUNK_MS = 20  # 600 milliseconds chunk size for processing
# Rate limiting and delays removed - no restrictions
DEEPGRAM_FIRST_CHUNK_MS = int(os.getenv("DEEPGRAM_FIRST_CHUNK_MS", "50"))
DEEPGRAM_TTFB_REQUIRE_FINAL = os.getenv("DEEPGRAM_TTFB_REQUIRE_FINAL", "false").lower() == "true"

def download_audio_sync(url):
    """
    Downloads an audio file from a given URL to a temporary file.
    """
    import requests
    response = requests.get(url)
    response.raise_for_status()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(response.content)
    tmp.close()
    return tmp.name

def read_audio_chunks(file_path, chunk_ms=CHUNK_MS):
    """
    Reads an audio file and divides it into chunks.
    """
    audio, samplerate = sf.read(file_path, dtype="int16")
    if samplerate != config["target_sample_rate"]:
        raise ValueError(f"Sample rate mismatch: expected {config['target_sample_rate']}, got {samplerate}")
    samples_per_chunk = int(samplerate * (chunk_ms / 1000))
    chunks = []
    for start in range(0, len(audio), samples_per_chunk):
        chunk = audio[start:start + samples_per_chunk]
        chunks.append(chunk.tobytes())
    audio_duration = len(audio) / samplerate
    return chunks, audio_duration

def format_timestamp(ts):
    """
    Formats a Unix timestamp (seconds since epoch) to 'HH:MM:SS'.
    """
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).strftime('%H:%M:%S')

# <-- ADDED YOUR PUNCTUATION REMOVAL FUNCTION HERE -->
def remove_punctuation(text: str) -> str:
    """
    Removes common punctuation from a string.
    """
    if not text:
        return ""
    punctuation_pattern = r"[.,!?;:।\"()\[\]{}<>|/@#\$%^&*+=~`\\-]"
    return re.sub(punctuation_pattern, '', text).strip()


def process_audio_sync(url, true_transcription):
    """
    Processes a single audio file via Deepgram's real-time streaming API.
    """
    ws_url = (
        f"wss://api.deepgram.com/v1/listen?"
        f"language={config['deepgram_language']}&"
        f"model={config['deepgram_model']}&"
        f"smart_format={str(config['deepgram_smart_formatting']).lower()}&"
        f"encoding=linear16&"
        f"sample_rate={config['target_sample_rate']}&"
        f"interim_results=true"
    )

    # Download audio
    downloaded_file = download_audio_sync(url)
    chunks, audio_duration = read_audio_chunks(downloaded_file)
    os.remove(downloaded_file)

    # Variables to track timings and results
    final_transcription = ""
    final_parts = []
    first_transcription_time_raw = None
    first_chunk_sent_time_raw = None
    first_is_final_received_time_raw = None
    last_is_final_received_time_raw = None
    end_time_raw = None

    # Open websocket connection
    ws = create_connection(ws_url, header=[f"Authorization: Token {DEEPGRAM_API_KEY}"])

    def receiver():
        """
        Thread to receive and process messages from the Deepgram websocket.
        """
        nonlocal final_transcription, first_transcription_time_raw, first_is_final_received_time_raw, last_is_final_received_time_raw, final_parts
        while True:
            try:
                msg = ws.recv()
            except WebSocketTimeoutException:
                continue
            if not msg:
                break
            
            data = json.loads(msg)
            channel = data.get("channel")
            if isinstance(channel, dict) and "alternatives" in channel:
                transcript = channel["alternatives"][0].get("transcript", "")
                
                # Capture the time of the first transcription result
                if transcript and first_transcription_time_raw is None:
                    first_transcription_time_raw = time.time()
                
                # Append finalized segment text
                if data.get("is_final", False) is True and transcript:
                    current_time = time.time()
                    if first_is_final_received_time_raw is None:
                        first_is_final_received_time_raw = current_time
                    last_is_final_received_time_raw = current_time
                    final_parts.append(transcript)
            
            # The 'FinalTranscript' message type signifies the end of the transcription
            if data.get("type") == "FinalTranscript":
                break
        
        final_joined = " ".join(p.strip() for p in final_parts if p.strip())
        final_transcription = final_joined.strip()

    # Start the receiver thread
    receiver_thread = threading.Thread(target=receiver, daemon=True)
    receiver_thread.start()

    # Send audio chunks
    for i, chunk in enumerate(chunks):
        if i == 0:
            first_chunk_sent_time_raw = time.time()
            # Send a smaller priming first chunk
            if 0 < DEEPGRAM_FIRST_CHUNK_MS < CHUNK_MS:
                priming_bytes = int(len(chunk) * (DEEPGRAM_FIRST_CHUNK_MS / CHUNK_MS))
                priming_bytes = max(1, priming_bytes)
                ws.send(chunk[:priming_bytes], opcode=websocket.ABNF.OPCODE_BINARY)
                remainder = chunk[priming_bytes:]
                if remainder:
                    ws.send(remainder, opcode=websocket.ABNF.OPCODE_BINARY)
            else:
                ws.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
        else:
            ws.send(chunk, opcode=websocket.ABNF.OPCODE_BINARY)
        
        # Rate limiting and delays removed - no restrictions

    # Close the stream
    ws.send(json.dumps({"type": "CloseStream"}))
    receiver_thread.join(timeout=30)
    end_time_raw = time.time()
    ws.close()

    # Calculate metrics
    ttfb = (first_transcription_time_raw - first_chunk_sent_time_raw) if (first_transcription_time_raw and first_chunk_sent_time_raw) else None
    if DEEPGRAM_TTFB_REQUIRE_FINAL and not final_transcription:
        ttfb = None
    
    rtf = ((end_time_raw - first_chunk_sent_time_raw) / audio_duration) if first_chunk_sent_time_raw else None

    # <-- APPLY PUNCTUATION REMOVAL BEFORE RETURNING -->
    processed_predicted_transcription = remove_punctuation(final_transcription)
    processed_true_transcription = remove_punctuation(true_transcription)

    return {
        "audio_file": url,
        "true_transcription": processed_true_transcription,
        "predicted_transcription": processed_predicted_transcription,
        "first_chunk_sent_time": format_timestamp(first_chunk_sent_time_raw),
        "first_transcription_received_time": format_timestamp(first_transcription_time_raw),
        "first_is_final_received_time": format_timestamp(first_is_final_received_time_raw),
        "last_is_final_received_time": format_timestamp(last_is_final_received_time_raw),
        "ttfb_seconds": round(ttfb, 3) if ttfb else None,
        "rtf": round(rtf, 3) if rtf is not None else None
    }

def main():
    """
    Main function to read a list of audio files from an Excel sheet,
    process each one, and save the results to a new Excel file.
    """
    if not os.path.exists(INPUT_XLSX):
        print(f"Error: Input file '{INPUT_XLSX}' not found.")
        return

    df = pd.read_excel(INPUT_XLSX)
    results = []

    for _, row in df.iterrows():
        url = row["audio_file"]
        true_transcription = row["true_transcription"]
        print(f"Processing: {url}")
        result = process_audio_sync(url, true_transcription)
        results.append(result)

    out_df = pd.DataFrame(results)
    out_df.to_excel(OUTPUT_XLSX, index=False)
    print(f"Results saved to {OUTPUT_XLSX}")

if __name__ == "__main__":
    main()