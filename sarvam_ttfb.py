import asyncio

# --- Fix for uvloop or custom event loop issues ---
asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())

import websockets
import pandas as pd
import requests
import os
import time
import json
import base64
from dotenv import load_dotenv
from pydub import AudioSegment
from io import BytesIO
import aiohttp
import urllib.parse

# Load environment variables from .env file
load_dotenv()

API_KEY = os.getenv("SARVAMSTREAMIN_API_KEY")
if not API_KEY:
    raise ValueError("SARVAMSTREAMIN_API_KEY not found in .env file.")

SARVAM_LANGUAGE_CODE = os.getenv("SARVAM_LANGUAGE_CODE", "hi-IN")
SARVAM_MODEL = "saarika:v2.5"
SARVAM_ENABLE_WORD_TIMESTAMPS = os.getenv("SARVAM_ENABLE_WORD_TIMESTAMPS", "false").lower() == "true"

CHUNK_DURATION_MS = 100
INPUT_FILE = "input.xlsx"
# Rate limiting and delays removed - no restrictions
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit
SARVAM_AUDIO_ENCODING = os.getenv("SARVAM_AUDIO_ENCODING", "audio/wav").lower()  # 'audio/wav' (default) or 'linear16'


async def process_audio_file(session, row: pd.Series, api_key: str):
    audio_url = row["audio_file"]
    true_transcription = row["true_transcription"]

    print(f"Processing audio file from: {audio_url}")

    transcribed_text = ""
    ttfb = None
    rtf = None

    # Download audio
    try:
        async with session.get(audio_url) as response:
            response.raise_for_status()
            audio_data_io = BytesIO(await response.read())

            audio = AudioSegment.from_file(audio_data_io)
            total_audio_duration_seconds = audio.duration_seconds

            print(f"Total audio duration: {total_audio_duration_seconds:.2f} seconds")

    except Exception as e:
        print(f"Error downloading or processing audio from {audio_url}: {e}")
        return {
            "audio_url": audio_url,
            "true_transcription": true_transcription,
            "transcribed_text": "Error",
            "ttfb": None,
            "rtf": None,
        }

    # Build WebSocket URL
    websocket_url = (
        f"wss://api.sarvam.ai/speech-to-text/ws"
        f"?language-code={SARVAM_LANGUAGE_CODE}"
        f"&model=saarika:v2.5"
    )
    if SARVAM_ENABLE_WORD_TIMESTAMPS:
        websocket_url += "&enable-word-timestamps=true"

    headers = {"api-subscription-key": api_key}

    try:
        # Try with additional_headers; fallback to extra_headers for older websockets versions
        try:
            connect_ctx = websockets.connect(
                uri=websocket_url,
                additional_headers=headers,
                open_timeout=30,
                ping_interval=None,
                ping_timeout=None
            )
        except TypeError:
            # Older versions may not support additional_headers or open_timeout
            connect_ctx = websockets.connect(
                uri=websocket_url,
                extra_headers=headers
            )

        async with connect_ctx as websocket:

            first_chunk_sent_time = None
            last_chunk_sent_time = None
            first_transcription_received_time = None
            last_transcription_received_time = None

            # Wait for handshake/connected message (avoid dropping early audio)
            try:
                for _ in range(3):
                    msg = await asyncio.wait_for(websocket.recv(), timeout=5)
                    try:
                        data = json.loads(msg)
                        msg_type = data.get("type")
                        if msg_type in ("connected", "ready", "session_started"):
                            print("[Sarvam] Handshake ok:", msg_type)
                            break
                        if msg_type == "error":
                            err_msg = (data.get("data", {}) or {}).get("message", "Unknown API error")
                            print(f"[Sarvam] Handshake error: {err_msg}")
                            return {
                                "audio_url": audio_url,
                                "true_transcription": true_transcription,
                                "transcribed_text": "WebSocket Error",
                                "ttfb": None,
                                "rtf": None,
                            }
                    except Exception:
                        # Non-JSON or irrelevant message, continue
                        continue
            except asyncio.TimeoutError:
                # Proceed anyway if no handshake response
                print("[Sarvam] No handshake message within 5s; proceeding to stream")

            transcription_task = asyncio.create_task(receive_transcription(websocket))

            # Send each pydub segment as its own tiny WAV frame to avoid invalid audio payloads
            num_chunks = int(total_audio_duration_seconds * 1000 / CHUNK_DURATION_MS)
            for i in range(num_chunks):
                start_time_ms = i * CHUNK_DURATION_MS
                end_time_ms = start_time_ms + CHUNK_DURATION_MS
                segment = (
                    audio[start_time_ms:end_time_ms]
                    .set_frame_rate(TARGET_SAMPLE_RATE)
                    .set_channels(TARGET_CHANNELS)
                    .set_sample_width(TARGET_SAMPLE_WIDTH)
                )
                out_f = BytesIO()
                segment.export(out_f, format="wav")
                chunk_bytes = out_f.getvalue()
                if not chunk_bytes:
                    continue
                encoded_chunk = base64.b64encode(chunk_bytes).decode("utf-8")
                audio_message = {
                    "audio": {
                        "data": encoded_chunk,
                        "sample_rate": TARGET_SAMPLE_RATE,
                        "encoding": "audio/wav",
                    }
                }
                if first_chunk_sent_time is None:
                    first_chunk_sent_time = time.time()
                    print(f"[Sarvam] First chunk bytes: {len(chunk_bytes)}")
                await websocket.send(json.dumps(audio_message))
                last_chunk_sent_time = time.time()
                        # Rate limiting and delays removed - no restrictions

            # Send EOF after all audio chunks are sent
            await websocket.send(json.dumps({"eof": 1}))
            transcribed_text, first_transcription_received_time, last_transcription_received_time = await transcription_task

            if first_transcription_received_time and first_chunk_sent_time:
                ttfb = first_transcription_received_time - first_chunk_sent_time

            if last_transcription_received_time and first_chunk_sent_time and total_audio_duration_seconds > 0:
                processing_time = last_transcription_received_time - first_chunk_sent_time
                rtf = processing_time / total_audio_duration_seconds

    except Exception as e:
        print(f"WebSocket error for {audio_url}: {e}")
        transcribed_text = "WebSocket Error"

    return {
        "audio_url": audio_url,
        "true_transcription": true_transcription,
        "transcribed_text": transcribed_text,
        "ttfb": ttfb,
        "rtf": rtf,
    }


async def receive_transcription(websocket):
    transcribed_text = ""
    first_transcription_received_time = None
    last_transcription_received_time = None

    try:
        async for message in websocket:
            try:
                data = json.loads(message)
            except Exception:
                # Non-JSON message; skip
                continue

            # Handle common Sarvam response shapes
            payload = data.get("data") if isinstance(data, dict) else None
            transcript_candidate = None
            if isinstance(payload, dict):
                transcript_candidate = (
                    payload.get("transcript")
                    or (payload.get("utterance", {}) or {}).get("text")
                    or payload.get("text")
                )

            # Some implementations send transcript at top-level
            if not transcript_candidate and isinstance(data, dict):
                transcript_candidate = data.get("transcript") or data.get("text")

            if transcript_candidate:
                if first_transcription_received_time is None:
                    first_transcription_received_time = time.time()
                last_transcription_received_time = time.time()
                transcribed_text = transcript_candidate
            elif data.get("type") == "error":
                err_msg = (data.get("data", {}) or {}).get("message", "Unknown API error")
                print(f"Sarvam API error: {err_msg}")
                break

    except websockets.exceptions.ConnectionClosed:
        print("WebSocket connection closed by server.")

    last_transcription_received_time = time.time()
    return transcribed_text, first_transcription_received_time, last_transcription_received_time


async def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file '{INPUT_FILE}' not found.")
        return

    try:
        df = pd.read_excel(INPUT_FILE)
    except Exception as e:
        print(f"Error reading {INPUT_FILE}: {e}")
        return

    async with aiohttp.ClientSession() as session:
        results = []
        for _, row in df.iterrows():
            result = await process_audio_file(session, row, API_KEY)
            results.append(result)

    results_df = pd.DataFrame(results)
    print("\n--- Final Results ---")
    print(results_df.to_string())


if __name__ == "__main__":
    asyncio.run(main())
