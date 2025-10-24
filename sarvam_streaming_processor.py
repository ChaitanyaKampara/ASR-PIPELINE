import asyncio
import base64
import json
import os
import re
import pandas as pd
import requests
import websockets
import time
from datetime import datetime
import tempfile
from pydub import AudioSegment
import logging
from config import SARVAM_CHUNK_DURATION_MS_TARGET
# Import configurations
import config

# --- Setup Logging ---
logger = logging.getLogger(__name__) # Use a named logger for better granularity

# --- Helper Functions ---
def remove_punctuation(text: str) -> str:
    """Removes common punctuation from a string."""
    if not text:
        return ""
    return re.sub(r"[.,!?;:।\"'()\[\]{}<>|/@#\$%^&*+=~`\\\-]", '', text).strip()

def format_timestamp(ts):
    """
    Formats a Unix timestamp (float) into a human-readable string with milliseconds (HH:MM:SS.ms).
    Returns 'TIMESTAMP_UNAVAILABLE' if the timestamp is None.
    """
    if ts is None:
        return 'TIMESTAMP_UNAVAILABLE'
    try:
        # Format to HH:MM:SS.ms, truncating microseconds to milliseconds
        return datetime.fromtimestamp(ts).strftime('%H:%M:%S.%f')[:-3]
    except (ValueError, TypeError):
        return 'Invalid Timestamp Value'

def download_audio(url):
    """
    Downloads an audio file from a given URL to a temporary file.
    Returns the path to the temporary file or None on failure.
    """
    try:
        response = requests.get(url, stream=True, timeout=config.DEEPGRAM_DOWNLOAD_TIMEOUT) # Using Deepgram's download timeout for consistency
        response.raise_for_status()
        # Basic check for suffix, assumes common audio formats
        suffix = ".mp3" if "mp3" in url.lower() else ".wav"
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        for chunk in response.iter_content(chunk_size=1024):
            temp_audio.write(chunk)
        temp_audio.close()
        logger.debug(f"Downloaded audio from {url} to {temp_audio.name}")
        return temp_audio.name
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to download {url}: {e}")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred during audio download for {url}: {e}")
        return None

def get_audio_duration(file_path):
    """
    Calculates the duration of an audio file in seconds using pydub.
    Requires ffmpeg to be installed and accessible in the system's PATH.
    Returns the duration in seconds or None on failure.
    """
    if not file_path or not os.path.exists(file_path):
        logger.warning(f"Audio file not found for duration calculation: {file_path}")
        return None
    try:
        audio = AudioSegment.from_file(file_path)
        duration = round(len(audio) / 1000.0, 4)  # milliseconds to seconds, increased precision
        logger.debug(f"Audio duration for {file_path}: {duration} seconds")
        return duration
    except Exception as e:
        logger.error(f"Failed to get duration for {file_path}: {e}. Ensure ffmpeg is installed and in your system's PATH.")
        return None


async def stream_audio_from_url_and_send(websocket, audio_url, chunk_duration_ms_target):
    """
    Streams audio from a given URL to the WebSocket in chunks.
    The 'chunk_duration_ms_target' defines the maximum desired duration for each chunk.
    This function simulates real-time streaming by pausing between sending chunks.
    Returns timestamps for when the first and last chunks were sent, and the total count.
    """
    sample_rate = 16000 # Standard sample rate for audio
    channels = 1        # Mono audio
    sample_size = 2     # 2 bytes per sample (16-bit audio)

    # Calculate the target size of each audio chunk in bytes
    chunk_size_bytes = int(sample_rate * (chunk_duration_ms_target / 1000) * channels * sample_size)

    first_chunk_sent_time = None
    last_chunk_sent_time = None
    chunks_sent_count = 0
    total_chunks = 0

    # Infer encoding from URL to better match source format
    lower_url = audio_url.lower()
    if lower_url.endswith('.mp3') or 'mp3' in lower_url:
        sarvam_encoding = 'audio/mpeg'
    elif lower_url.endswith('.wav') or 'wav' in lower_url:
        sarvam_encoding = 'audio/wav'
    else:
        sarvam_encoding = 'audio/wav'

    try:
        # Perform the streaming and compute total chunks from headers in the same request
        with requests.get(audio_url, stream=True, timeout=config.DEEPGRAM_DOWNLOAD_TIMEOUT) as r:
            r.raise_for_status()
            content_length = int(r.headers.get('content-length', 0))
            if content_length > 0:
                total_chunks = (content_length + chunk_size_bytes - 1) // chunk_size_bytes

            for i, chunk in enumerate(r.iter_content(chunk_size=chunk_size_bytes)):
                if not chunk:
                    break

                # Calculate actual chunk duration based on the actual bytes received
                actual_chunk_duration_ms = (len(chunk) / sample_size / channels) * (1000 / sample_rate)

                if first_chunk_sent_time is None:
                    first_chunk_sent_time = time.time()
                
                encoded_chunk = base64.b64encode(chunk).decode("utf-8")
                audio_message = {
                    "audio": {
                        "data": encoded_chunk,
                        "sample_rate": sample_rate,
                        "encoding": sarvam_encoding,
                    }
                }
                
                await websocket.send(json.dumps(audio_message))
                last_chunk_sent_time = time.time() # Update after sending the current chunk
                chunks_sent_count += 1

                # Cooperative yield to allow receive_task to run without introducing real delay
                await asyncio.sleep(0)
                
        logger.debug(f"Finished sending {chunks_sent_count} audio chunks for {audio_url}")

    except requests.exceptions.Timeout:
        logger.error(f"HTTP request to {audio_url} timed out during streaming.")
        raise requests.exceptions.Timeout(f"HTTP request to {audio_url} timed out.")
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching audio from {audio_url} during streaming: {e}")
        raise requests.exceptions.RequestException(f"Error fetching audio from {audio_url}: {e}")
    except Exception as e:
        logger.critical(f"An unexpected error occurred during audio streaming for {audio_url}: {e}")
        raise Exception(f"An unexpected error occurred during audio streaming for {audio_url}: {e}")
    
    # Check if the last chunk sent time is valid (should not be before first)
    if first_chunk_sent_time is not None and last_chunk_sent_time is not None:
        if first_chunk_sent_time > last_chunk_sent_time:
            logger.warning(f"Correcting last_chunk_sent_time for {audio_url}: was before first_chunk_sent_time. Setting to first_chunk_sent_time.")
            last_chunk_sent_time = first_chunk_sent_time

    return first_chunk_sent_time, last_chunk_sent_time, chunks_sent_count

async def stream_audio_from_file_pcm16(websocket, file_path: str, chunk_duration_ms_target: int, target_sample_rate: int = 16000) -> tuple[float | None, float | None, int]:
    """
    Streams a locally downloaded audio file as raw PCM16 (linear16) frames to the websocket.
    Ensures valid audio frames instead of slicing container bytes.
    Returns (first_chunk_sent_time, last_chunk_sent_time, chunks_sent_count).
    """
    try:
        segment = AudioSegment.from_file(file_path)
        # Normalize to mono, 16kHz, 16-bit PCM
        segment = segment.set_frame_rate(target_sample_rate).set_channels(1).set_sample_width(2)
        raw_data: bytes = segment.raw_data
    except Exception as e:
        logger.error(f"Failed to decode audio for PCM streaming from {file_path}: {e}")
        raise

    bytes_per_ms = int(target_sample_rate * 2 / 1000)  # 2 bytes per sample, mono
    chunk_bytes = max(bytes_per_ms * max(1, int(chunk_duration_ms_target)), bytes_per_ms)

    first_chunk_sent_time = None
    last_chunk_sent_time = None
    chunks_sent_count = 0

    for offset in range(0, len(raw_data), chunk_bytes):
        chunk = raw_data[offset: offset + chunk_bytes]
        if not chunk:
            break
        if first_chunk_sent_time is None:
            first_chunk_sent_time = time.time()
        encoded_chunk = base64.b64encode(chunk).decode("utf-8")
        msg = {
            "audio": {
                "data": encoded_chunk,
                "sample_rate": target_sample_rate,
                "encoding": "linear16",
            }
        }
        await websocket.send(json.dumps(msg))
        last_chunk_sent_time = time.time()
        chunks_sent_count += 1
        # Cooperative yield to allow receiver to process server messages
        await asyncio.sleep(0)

    return first_chunk_sent_time, last_chunk_sent_time, chunks_sent_count


async def receive_transcription(websocket, enable_word_timestamps):
    """
    Receives and accumulates transcription parts, including word-level timestamps if enabled.
    Returns the final transcription, collected word-level data, the count of transcription updates, and timestamps for when
    the first and last transcription updates were received.
    """
    final_transcription = ""
    word_level_timestamps = []
    first_transcription_received_time = None
    last_transcription_received_time = None # This will always be the timestamp of the very last transcript received
    transcription_updates_count = 0 # Counter for how many times a transcript update is received

    try:
        while True:
            response_json = await websocket.recv()
            response_data = json.loads(response_json)

            if "data" in response_data:
                data_payload = response_data["data"]
                
                # Update main transcription
                if "transcript" in data_payload:
                    current_transcript = data_payload["transcript"]
                    
                    # Capture the time when the FIRST transcription snippet is received
                    if first_transcription_received_time is None:
                        first_transcription_received_time = time.time() 
                        logger.debug(f"First transcription received at: {format_timestamp(first_transcription_received_time)}")
                    
                    # Always update last_transcription_received_time to the latest transcript
                    last_transcription_received_time = time.time()
                    
                    # Increment the counter for each transcription update
                    transcription_updates_count += 1
                    
                    # For this implementation, we take the last received full transcript.
                    final_transcription = current_transcript
                else:
                    # Log the full data payload if 'transcript' key is missing
                    logger.debug(f"Received non-transcript data payload: {data_payload}")


                # Collect word-level timestamps if enabled and available
                if enable_word_timestamps and "words" in data_payload and data_payload["words"]:
                    # Append words from this chunk. Each word typically has 'word', 'start', 'end'
                    word_level_timestamps.extend(data_payload["words"])
                    
            elif response_data.get("type") == "error":
                error_message = response_data.get('data', {}).get('message', 'Unknown API error')
                logger.error(f"Sarvam AI API Error during transcription: {error_message}")
                raise Exception(f"API Error: {error_message}")

    except websockets.exceptions.ConnectionClosedOK:
        logger.debug("WebSocket connection closed as expected during transcription reception.")
        # If the connection closes gracefully and we received at least one transcript,
        # ensure last_transcription_received_time is noted at the point of closure.
        # This covers cases where the very last piece of transcript data might not be explicitly tagged.
        if final_transcription and last_transcription_received_time is None:
             last_transcription_received_time = time.time()
             logger.debug(f"WebSocket closed gracefully, final transcription timestamp set to current time due to no prior update: {format_timestamp(last_transcription_received_time)}")

    except websockets.exceptions.ConnectionClosedError as e:
        logger.error(f"WebSocket closed with error during transcription reception: {e}")
        raise websockets.exceptions.ConnectionClosedError(f"WebSocket closed with error during transcription reception: {e}")
    except json.JSONDecodeError as e:
        logger.error(f"Error decoding JSON from API response: {e}. Raw response (first 200 chars): {response_json[:200]}...")
        raise json.JSONDecodeError(f"Error decoding JSON from API response: {e}. Raw response (first 200 chars): {response_json[:200]}...", response_json, 0)
    except asyncio.CancelledError:
        logger.debug("Transcription reception task was cancelled (e.g., due to timeout).")
        # If cancelled, last_transcription_received_time should reflect the time of cancellation
        # if some transcription was already received.
        if final_transcription and last_transcription_received_time is None:
             last_transcription_received_time = time.time() # Capture time of cancellation
             logger.debug(f"Transcription reception cancelled, final timestamp set to current time: {format_timestamp(last_transcription_received_time)}")
    except Exception as e:
        logger.critical(f"An unexpected error occurred during transcription reception: {e}")
        raise e

    # Return the transcription, word-level timestamps, and general timestamps.
    return final_transcription.strip(), word_level_timestamps, transcription_updates_count, first_transcription_received_time, last_transcription_received_time


async def process_single_audio_item_sarvam(audio_item, language_code, api_key, enable_word_timestamps):
    """
    Connects to the Sarvam AI STT WebSocket, streams audio, and receives transcription for a single audio item.
    This function is designed to be run sequentially by the main pipeline.
    """
    audio_url = audio_item['audio_file']
    true_transcription = audio_item.get('true_transcription', '') # Keep original for output
    
    # Capture the very start of the processing for this audio file
    start_processing_time = time.time() # This variable is kept for potential future use or debugging

    websocket_url = f"wss://api.sarvam.ai/speech-to-text/ws?language-code={language_code}&model={config.SARVAM_MODEL}"
    if enable_word_timestamps:
        websocket_url += "&enable-word-timestamps=true"
    
    predicted_transcription = ""
    word_level_timestamps_result = [] # Will store word-level data if available
    error_message = None

    first_chunk_sent_time = None
    last_chunk_sent_time = None
    chunks_sent_count = 0
    transcription_updates_count = 0 # To store the count of transcription updates
    first_transcription_received_time = None # Timestamp when the very first transcript snippet arrives
    last_transcription_received_time = None # Timestamp when the very last transcript snippet arrives (or connection closes)
    local_audio_duration_sec = None # Will store locally calculated audio duration
    
    first_chunk_delay = 0.0 # Will store the actual duration of the first chunk in seconds

    temp_audio_file_path = None # To store the path of the downloaded temp file

    try:
        # 1. Download audio locally to calculate its duration
        logger.debug(f"Starting download for: {audio_url}")
        temp_audio_file_path = download_audio(audio_url)
        if temp_audio_file_path:
            local_audio_duration_sec = get_audio_duration(temp_audio_file_path)
            if local_audio_duration_sec is None:
                error_message = f"Transcription Failed (Could not determine audio duration for {audio_url})"
                logger.error(error_message)
                # Return immediately with error data if audio duration cannot be determined
                return {
                    'audio_file': audio_url,
                    'true_transcription': true_transcription,
                    'predicted_transcription_sarvam': error_message,
                    'chunks_sent_count': 0,
                    'transcription_updates_count': 0,
                    'first_chunk_sent_timestamp': 'TIMESTAMP_UNAVAILABLE',
                    'last_chunk_sent_timestamp': 'TIMESTAMP_UNAVAILABLE',
                    'first_transcription_received_timestamp': 'TIMESTAMP_UNAVAILABLE',
                    'last_transcription_received_timestamp': 'TIMESTAMP_UNAVAILABLE',
                    'audio_duration_sec': '0.0000',
                    'total_chunk_stream_duration_sec': '0.0000',
                    'ttfb_sec': '0.0000',
                    'rtf': '0.0000',
                    'word_level_timestamps': '[]'
                }
        else:
            error_message = f"Transcription Failed (Could not download audio from {audio_url})"
            logger.error(error_message)
            # Return immediately with error data if audio cannot be downloaded
            return {
                'audio_file': audio_url,
                'true_transcription': true_transcription,
                'predicted_transcription_sarvam': error_message,
                'chunks_sent_count': 0,
                'transcription_updates_count': 0,
                'first_chunk_sent_timestamp': 'TIMESTAMP_UNAVAILABLE',
                'last_chunk_sent_timestamp': 'TIMESTAMP_UNAVAILABLE',
                'first_transcription_received_timestamp': 'TIMESTAMP_UNAVAILABLE',
                'last_transcription_received_timestamp': 'TIMESTAMP_UNAVAILABLE',
                'audio_duration_sec': '0.0000',
                'total_chunk_stream_duration_sec': '0.0000',
                'ttfb_sec': '0.0000',
                'rtf': '0.0000',
                'word_level_timestamps': '[]'
            }


        # 2. Establish WebSocket connection and perform streaming/transcription
        logger.debug(f"Connecting to WebSocket: {websocket_url}")
        async with websockets.connect(
            websocket_url,
            additional_headers={"api-subscription-key": api_key},
            ping_interval=None, # Disable automatic pings from websockets library
            ping_timeout=None # Disable automatic ping timeout
        ) as websocket:
            logger.debug(f"WebSocket connection established for {audio_url}. Starting streaming and reception tasks.")
            # Create tasks for sending audio and receiving transcription
            # Stream decoded PCM16 from the locally downloaded file for better compatibility
            send_task = asyncio.create_task(stream_audio_from_file_pcm16(websocket, temp_audio_file_path, config.SARVAM_CHUNK_DURATION_MS_TARGET))
            receive_task = asyncio.create_task(receive_transcription(websocket, enable_word_timestamps))

            try:
                # Await the send task, capturing the new return value for chunks_sent_count
                first_chunk_sent_time, last_chunk_sent_time, chunks_sent_count = \
                    await asyncio.wait_for(send_task, timeout=config.RECEIVE_TIMEOUT)
                
                # Rate limiting and delays removed - no restrictions

                logger.debug(f"Finished sending audio for {audio_url}. Sending EOF.")
                
                # Send EOF after all audio chunks are sent
                await websocket.send(json.dumps({"eof": 1}))

                # Use a dynamic timeout based on the local audio duration to allow finalization
                dynamic_receive_timeout = max(config.RECEIVE_TIMEOUT, (local_audio_duration_sec or 0) + 15)
                predicted_transcription, word_level_timestamps_result, transcription_updates_count, first_transcription_received_time, last_transcription_received_time = \
                    await asyncio.wait_for(receive_task, timeout=dynamic_receive_timeout)
                logger.debug(f"Received transcription for {audio_url}.")

            except asyncio.TimeoutError:
                error_message = "Transcription Failed (Timeout)"
                logger.error(f"Timeout processing {audio_url}.")
            except Exception as e:
                error_message = f"Transcription Failed (Error: {e})"
                logger.error(f"Error during streaming or reception for {audio_url}: {e}")
            finally:
                # Ensure all tasks are cancelled if they haven't completed
                if not send_task.done(): send_task.cancel()
                if not receive_task.done(): receive_task.cancel()
                # Await tasks to properly clean up any pending operations, ignoring CancelledError
                try: 
                    await asyncio.gather(send_task, receive_task, return_exceptions=True)
                except asyncio.CancelledError: 
                    pass # Handle cancellation gracefully

                # Robust Fallback for transcription timestamps:
                if error_message: # An error already happened, so no valid timestamps should be recorded
                    first_transcription_received_time = None
                    last_transcription_received_time = None
                elif first_transcription_received_time is None:
                    # If no transcription data ever came (even if no explicit error was raised), set to None
                    # This ensures TTFB and RTF will also show as unavailable.
                    last_transcription_received_time = None # If first is None, last must also be None
                    logger.warning(f"No transcription data received for {audio_url}, setting transcription timestamps to None.")
                elif last_transcription_received_time is None:
                    # This case is less likely given the current receive_transcription logic,
                    # but as a safeguard, if first_transcription_received_time exists but last does not,
                    # set last to the current time (when the receive_task finished/was cancelled).
                    last_transcription_received_time = time.time()
                    logger.warning(f"Last transcription timestamp was None for {audio_url} but first was present. Setting last to task completion time.")


    except websockets.exceptions.InvalidURI as e:
        error_message = f"Transcription Failed (Invalid WebSocket URI: {e})"
        logger.error(error_message)
    except websockets.exceptions.ConnectionClosedOK:
        logger.debug(f"WebSocket connection for {audio_url} closed gracefully.")
    except websockets.exceptions.ConnectionClosedError as e:
        error_message = f"Transcription Failed (WebSocket connection error: {e})"
        logger.error(error_message)
    except requests.exceptions.RequestException as e:
        error_message = f"Transcription Failed (Audio fetch error: {e})"
        logger.error(error_message)
    except Exception as e:
        error_message = f"Transcription Failed (Unexpected error: {e})"
        logger.critical(f"An unhandled error occurred in process_single_audio_item_sarvam for {audio_url}: {e}")
    finally:
        # Clean up the temporary audio file
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
            os.remove(temp_audio_file_path)
            logger.debug(f"Cleaned up temporary audio file: {temp_audio_file_path}")

    # Prepare and return the result for this single audio item
    predicted_transcription_final = predicted_transcription
    if error_message:
        processing_status = "Failed"
        predicted_transcription_final = error_message
    else:
        processing_status = "Success"
        predicted_transcription_final = remove_punctuation(predicted_transcription_final)

    ttfb_sec_val = 0.0
    rtf_val = 0.0
    total_chunk_stream_duration_sec = 0.0 

    # If the final transcription is empty, we will set all related timing metrics to '' (empty string)
    if not predicted_transcription_final:
        first_chunk_sent_time = None
        last_chunk_sent_time = None
        first_transcription_received_time = None
        last_transcription_received_time = None
        ttfb_sec_val = ''
        rtf_val = ''
        total_chunk_stream_duration_sec = ''
        predicted_transcription_final = ''
    else:
        # Calculate TTFB (Time from first chunk sent to first transcription received)
        if first_chunk_sent_time is not None and first_transcription_received_time is not None:
            ttfb_sec_val = round(first_transcription_received_time - first_chunk_sent_time, 4)
        
        # Calculate Total Chunk Stream Duration (from first chunk sent to last chunk sent)
        if first_chunk_sent_time is not None and last_chunk_sent_time is not None:
            total_chunk_stream_duration_sec = round(last_chunk_sent_time - first_chunk_sent_time, 4)

        # Ensure local_audio_duration_sec has a value for RTF calculation
        if local_audio_duration_sec is None:
            local_audio_duration_sec = 0.0 # Default to 0 if duration not found
        
        # Calculate RTF (Real-Time Factor: total streaming/transcription time divided by audio duration)
        # Total streaming/transcription time is from when the first chunk was sent until the last transcription was received.
        if first_chunk_sent_time is not None and last_transcription_received_time is not None and \
           local_audio_duration_sec > 0:
            rtf_val = round((last_transcription_received_time - first_chunk_sent_time) / local_audio_duration_sec, 4)
        elif local_audio_duration_sec == 0:
            rtf_val = "AUDIO_DURATION_ZERO" # Indicate if audio duration is zero

    # This block below is redundant if the check is robustly handled in stream_audio_from_url_and_send
    if first_chunk_sent_time is not None and last_chunk_sent_time is not None:
        if first_chunk_sent_time > last_chunk_sent_time:
            logger.warning("first_chunk_sent_time > last_chunk_sent_time, correcting last_chunk_sent_time in final result calculation (should be handled upstream).")
            last_chunk_sent_time = first_chunk_sent_time

    if error_message and not predicted_transcription_final == '':
        # If there was an error, ensure all relevant timestamps are None so they show as UNAVAILABLE
        first_chunk_sent_time = None
        last_chunk_sent_time = None
        first_transcription_received_time = None
        last_transcription_received_time = None
        ttfb_sec_val = 0.0
        rtf_val = 0.0
        total_chunk_stream_duration_sec = 0.0
        chunks_sent_count = 0
        transcription_updates_count = 0

    return {
        'audio_file': audio_url,
        'true_transcription': true_transcription,
        'predicted_transcription_sarvam': predicted_transcription_final,
        'chunks_sent_count': chunks_sent_count,
        'transcription_updates_count': transcription_updates_count,
        'first_chunk_sent_timestamp': format_timestamp(first_chunk_sent_time),
        'last_chunk_sent_timestamp': format_timestamp(last_chunk_sent_time),
        'first_transcription_received_timestamp': format_timestamp(first_transcription_received_time),
        'last_transcription_received_timestamp': format_timestamp(last_transcription_received_time),
        'audio_duration_sec': f"{local_audio_duration_sec:.4f}",
        'total_chunk_stream_duration_sec': f"{total_chunk_stream_duration_sec:.4f}" if isinstance(total_chunk_stream_duration_sec, (int, float)) else total_chunk_stream_duration_sec,
        'ttfb_sec': f"{ttfb_sec_val:.4f}" if isinstance(ttfb_sec_val, (int, float)) else ttfb_sec_val,
        'rtf': f"{rtf_val:.4f}" if isinstance(rtf_val, (int, float)) else rtf_val,
        'word_level_timestamps': json.dumps(word_level_timestamps_result, ensure_ascii=False) if enable_word_timestamps else '[]'
    }

async def run_sarvam_processor(audio_items_to_process: list[dict]):
    """
    Processes a list of audio items with no rate limiting or delays.
    """
    api_key = config.SARVAM_API_KEY
    if not api_key:
        logger.error("SARVAM_API_KEY is not set in .env. Cannot proceed with Sarvam.AI processing.")
        return []

    logger.info(f"Sarvam.AI Processor: Received {len(audio_items_to_process)} audio items for processing.")
    language_code = config.SARVAM_LANGUAGE_CODE
    enable_word_timestamps = config.SARVAM_ENABLE_WORD_TIMESTAMPS
    
    # Rate limiting removed - no delays or restrictions
    
    results = []
    
    for i, item in enumerate(audio_items_to_process):
        # Record the start time of the current request.
        request_start_time = time.time()
        
        # Process the single audio item.
        result = await process_single_audio_item_sarvam(item, language_code, api_key, enable_word_timestamps)
        results.append(result)
        
        # Rate limiting removed - no delays or restrictions

    logger.info(f"Sarvam.AI Processor: Completed processing {len(results)} audio items.")
    return results