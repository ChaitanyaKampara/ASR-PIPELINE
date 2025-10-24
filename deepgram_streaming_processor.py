import os
import json
import wave
import time
import tempfile
import asyncio
import aiohttp
import torchaudio
import soundfile as sf
import pandas as pd
import logging
from tqdm.asyncio import tqdm
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple, Optional

# All configurations are now imported directly from config.py
from config import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_CHUNK_DURATION_MS,
    DEEPGRAM_LANGUAGE,
    DEEPGRAM_MODEL,
    DEEPGRAM_SMART_FORMATTING,
    DEEPGRAM_MIN_CHUNK_DURATION,
    DEEPGRAM_DOWNLOAD_RETRIES,
    DEEPGRAM_DOWNLOAD_TIMEOUT,
    DEEPGRAM_MAX_RETRIES,
    # Rate limiting and delays removed - no restrictions
    DEEPGRAM_TARGET_SAMPLE_RATE,
    MAX_PARALLEL_WORKERS,
    DEEPGRAM_TARGET_DBFS
)

logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

STREAM_BUFFER_SIZE_BYTES = 1024

try:
    import torch
    import websockets
except ImportError:
    logger.warning("PyTorch or Websockets not found. Volume normalization/WebSocket connections might behave unexpectedly.")
    torch = None

class DeepgramTranscriber:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        # Rate limiting removed - no delays or restrictions

    def format_timestamp(self, dt_object: Optional[datetime]) -> str:
        """
        Formats a datetime object into a 'HH:MM:SS.ms' string.
        Returns 'N/A' if the object is None or cannot be formatted.
        """
        if dt_object is None:
            return "N/A"
        try:
            return dt_object.strftime('%H:%M:%S.%f')[:-3]
        except Exception as e:
            logger.error(f"Error formatting timestamp {dt_object}: {e}")
            return "Invalid Time"

    def normalize_volume(self, waveform, target_dBFS: float):
        if torch is None:
            logger.warning("Torch not available for volume normalization. Skipping.")
            return waveform
        rms = waveform.pow(2).mean().sqrt()
        scalar = 10 ** (target_dBFS / 20) / (rms + 1e-6)
        return waveform * scalar

    def preprocess_audio(self, file_path: str, target_sr: int, target_dbfs: float):
        try:
            waveform, sr = torchaudio.load(file_path)

            if torch:
                waveform = self.normalize_volume(waveform, target_dBFS=target_dbfs)

            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            if sr != target_sr:
                logger.debug(f"Resampling audio from {sr} Hz to {target_sr} Hz.")
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
                waveform = resampler(waveform)

            return waveform, target_sr
        except Exception as e:
            logger.error(f"Error during audio preprocessing for {file_path}: {e}")
            raise

    def chunk_audio(self, file_path: str, chunk_duration_ms: int, min_chunk_duration_sec: float, target_sr: int, target_dbfs: float) -> Tuple[List[Tuple[str, float]], float]:
        waveform, sr = self.preprocess_audio(file_path, target_sr=target_sr, target_dbfs=target_dbfs)
        total_samples = waveform.shape[1]
        total_duration_sec = total_samples / sr
        chunks_info = []
        chunk_samples = int(chunk_duration_ms * sr / 1000)
        logger.info(f"Splitting audio into chunks of ~{chunk_duration_ms}ms (equivalent to {chunk_samples} samples).")
        start_sample = 0
        chunk_index = 0
        while start_sample < total_samples:
            end_sample = min(start_sample + chunk_samples, total_samples)
            chunk = waveform[:, start_sample:end_sample]
            actual_chunk_samples = end_sample - start_sample
            actual_duration_sec = actual_chunk_samples / sr
            if actual_duration_sec < min_chunk_duration_sec and chunk_index > 0:
                logger.debug(f"Skipping very short final chunk {chunk_index + 1} with duration {actual_duration_sec:.2f}s.")
                break
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                sf.write(f.name, chunk.squeeze().numpy(), sr, format='WAV')
                logger.debug(f"Created chunk file: {f.name} (Duration: {actual_duration_sec:.4f}s)")
                chunks_info.append((f.name, actual_duration_sec))
            start_sample = end_sample
            chunk_index += 1
        return chunks_info, total_duration_sec
    
    async def download_audio_from_url(self, url: str, output_path: str, download_retries: int, download_timeout: int) -> bool:
        current_download_retries = 0
        while current_download_retries < download_retries:
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=download_timeout)) as session:
                    async with session.get(url) as response:
                        response.raise_for_status()
                        with open(output_path, 'wb') as f:
                            while True:
                                chunk = await response.content.read(STREAM_BUFFER_SIZE_BYTES)
                                if not chunk:
                                    break
                                f.write(chunk)
                        logger.debug(f"Successfully downloaded {url} to {output_path}")
                        return True
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                current_download_retries += 1
                logger.warning(f"Download attempt {current_download_retries}/{download_retries} failed for {url}: {e}. Retrying...")
                # Rate limiting and delays removed - no restrictions
            except Exception as e:
                logger.error(f"An unexpected error occurred during download of {url}: {e}")
                break
        logger.error(f"Failed to download audio from {url} after {download_retries} attempts.")
        return False

    async def transcribe_audio_stream_with_deepgram_chunks(self, original_audio_filename: str, chunks_info: List[Tuple[str, float]]) -> Tuple[str, Optional[datetime], Optional[datetime], Optional[datetime], Optional[datetime], int, int]:
        config = self.config
        url = (
            f"wss://api.deepgram.com/v1/listen?"
            f"language={config['deepgram_language']}&"
            f"model={config['deepgram_model']}&"
            f"smart_format={str(config['deepgram_smart_formatting']).lower()}&"
            f"encoding=linear16&"
            f"sample_rate={config['target_sample_rate']}"
        )
        retries = 0
        while retries < config['max_retries']:
            first_chunk_sent_time = None
            last_chunk_sent_time = None
            first_is_final_received_time = None
            last_is_final_received_time = None
            final_transcription = ""
            deepgram_interim_transcription_count = 0
            deepgram_isfinal_transcription_count = 0
            previous_transcript_part = ""
            previous_final_transcript_part = ""
            chunk_files_to_clean = [info[0] for info in chunks_info]

            try:
                # Rate limiting removed - no delays or restrictions

                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(
                        url, headers={"Authorization": f"Token {config['deepgram_api_key']}"}
                    ) as ws:
                        logger.debug(f"Deepgram WebSocket connected for {original_audio_filename}")
                        num_chunks = len(chunks_info)
                        for chunk_count, (chunk_path, actual_duration_sec) in enumerate(chunks_info, 1):
                            with open(chunk_path, "rb") as f:
                                chunk_data = f.read()
                            if chunk_count == 1:
                                first_chunk_sent_time = datetime.now()
                            await ws.send_bytes(chunk_data)
                            logger.debug(f"Sent chunk {chunk_count}/{num_chunks} (duration: {actual_duration_sec:.4f}s) for {original_audio_filename}")
                            # Rate limiting and delays removed - no restrictions
                        last_chunk_sent_time = datetime.now()
                        await ws.send_bytes(b'')
                        logger.debug(f"Finished sending all chunks and EOF for {original_audio_filename}. Waiting for final transcript.")
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                data = msg.json()
                                if data.get('type') == 'Error':
                                    error_message = data.get('message', 'Unknown Deepgram API Error')
                                    logger.error(f"Deepgram API Error for {original_audio_filename}: {error_message}")
                                    raise Exception(f"Deepgram API Error: {error_message}")
                                
                                if "channel" in data and "alternatives" in data["channel"]:
                                    alternatives = data["channel"]["alternatives"]
                                    if alternatives and "transcript" in alternatives[0]:
                                        transcript_part = alternatives[0]["transcript"].strip()

                                        # Increment interim count if the transcript has changed
                                        if transcript_part and transcript_part != previous_transcript_part:
                                            deepgram_interim_transcription_count += 1
                                            previous_transcript_part = transcript_part

                                        if data.get('is_final'):
                                            # Increment final count only if it's a final message and the transcript has changed from the last final one
                                            if transcript_part and transcript_part != previous_final_transcript_part:
                                                deepgram_isfinal_transcription_count += 1
                                                previous_final_transcript_part = transcript_part
                                            
                                            final_transcription += " " + transcript_part
                                
                                if data.get('is_final'):
                                    current_time = datetime.now()
                                    if first_is_final_received_time is None:
                                        first_is_final_received_time = current_time
                                    last_is_final_received_time = current_time
                                if data.get('speech_final') or (data.get('is_final') and not data.get('channel', {}).get('alternatives', [{'transcript': ''}])[0].get('transcript')):
                                    break
                            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
                            elif msg.type == aiohttp.WSMsgType.PING:
                                await ws.pong()
                            elif msg.type == aiohttp.WSMsgType.PONG:
                                pass
                            elif msg.type == aiohttp.WSMsgType.CLOSE:
                                break
                return final_transcription.strip(), first_chunk_sent_time, last_chunk_sent_time, first_is_final_received_time, last_is_final_received_time, deepgram_interim_transcription_count, deepgram_isfinal_transcription_count
            except Exception as e:
                retries += 1
                logger.error(f"Deepgram streaming error for {original_audio_filename} on attempt {retries}/{config['max_retries']}: {e}", exc_info=True)
                # Rate limiting and delays removed - no restrictions
                if retries >= config['max_retries']:
                    logger.error(f"Max retries reached for {original_audio_filename}. Aborting.")
                    return "", None, None, None, None, 0, 0
            finally:
                for chunk_file in chunk_files_to_clean:
                    if os.path.exists(chunk_file):
                        try:
                            os.remove(chunk_file)
                        except OSError as e:
                            logger.error(f"Error removing temporary chunk file {chunk_file}: {e}")

    async def process_row(self, row: Dict[str, Any]):
        original_audio_url = row['audio_file']
        true_transcription_text = row['true_transcription']
        temp_audio_file = None
        transcription_result = "ERROR: Failed to transcribe"
        download_success = False
        total_audio_duration_sec = 0.0
        num_chunks = 0
        deepgram_interim_transcription_count = 0
        deepgram_isfinal_transcription_count = 0
        first_chunk_sent = None
        last_chunk_sent = None
        first_is_final = None
        last_is_final = None
        ttfb = None
        rtf = None
        sent_audio_duration_sec = None

        logger.info(f"\n--- Starting processing for audio file: {original_audio_url} ---")

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_f:
                temp_audio_file = temp_f.name

            logger.info(f"Attempting to download {original_audio_url} to {temp_audio_file}...")
            download_success = await self.download_audio_from_url(original_audio_url, temp_audio_file, self.config['download_retries'], self.config['download_timeout'])
            
            if download_success:
                total_audio_duration_sec = get_wav_duration(temp_audio_file)
                logger.info(f"Download complete for {original_audio_url}. Duration: {total_audio_duration_sec:.2f}s.")
                chunks_info, _ = self.chunk_audio(temp_audio_file, self.config['chunk_duration_ms'], self.config['min_chunk_duration'], self.config['target_sample_rate'], self.config['target_dbfs'])
                num_chunks = len(chunks_info)

                if chunks_info:
                    logger.info(f"Created {num_chunks} chunks for {original_audio_url}. Starting Deepgram streaming transcription...")
                    (
                        transcription_result,
                        first_chunk_sent,
                        last_chunk_sent,
                        first_is_final,
                        last_is_final,
                        deepgram_interim_transcription_count,
                        deepgram_isfinal_transcription_count
                    ) = await self.transcribe_audio_stream_with_deepgram_chunks(original_audio_url, chunks_info)
                    
                    transcription_result = transcription_result.strip().rstrip("।.")
                    logger.info(f"Finished transcription for {original_audio_url}.")

                    # Handle empty transcription case specifically
                    if not transcription_result:
                        ttfb = ""
                        rtf = ""
                        sent_audio_duration_sec = ""
                    else:
                        if first_chunk_sent and last_chunk_sent:
                            sent_audio_duration_sec = (last_chunk_sent - first_chunk_sent).total_seconds()
                        
                        if first_chunk_sent and first_is_final:
                            ttfb = (first_is_final - first_chunk_sent).total_seconds()
                        
                        if last_is_final and first_chunk_sent and total_audio_duration_sec > 0:
                            total_transcription_processing_time = (last_is_final - first_chunk_sent).total_seconds()
                            rtf = total_transcription_processing_time / total_audio_duration_sec
                        elif total_audio_duration_sec == 0:
                            rtf = float('inf')
                            logger.warning(f"Audio duration is zero for {original_audio_url}, RTF set to infinity.")
                        else:
                            rtf = None
                else:
                    transcription_result = ""
                    logger.warning(f"No valid chunks found for {original_audio_url}.")
                    ttfb = ""
                    rtf = ""
                    sent_audio_duration_sec = ""
            else:
                transcription_result = "ERROR: Audio download failed."
                logger.error(f"Audio download failed for {original_audio_url}.")
        except Exception as e:
            logger.error(f"An unhandled error occurred processing URL {original_audio_url}: {e}", exc_info=True)
            transcription_result = f"ERROR: Unhandled exception during processing - {type(e).__name__}: {e}"
        finally:
            if temp_audio_file and os.path.exists(temp_audio_file):
                try:
                    os.remove(temp_audio_file)
                    logger.debug(f"Cleaned up temporary downloaded audio file: {temp_audio_file}")
                except OSError as e:
                    logger.error(f"Error removing temporary downloaded file {temp_audio_file}: {e}")

            logger.info(f"--- Finished processing for audio file: {original_audio_url} ---")
            logger.info(f"  Total Audio Duration: {total_audio_duration_sec:.4f}s")
            logger.info(f"  Sent Audio Duration: {sent_audio_duration_sec:.4f}s" if isinstance(sent_audio_duration_sec, (int, float)) else "  Sent Audio Duration: N/A")
            logger.info(f"  Number of Chunks: {num_chunks}")
            logger.info(f"  Deepgram Interim Transcription Count: {deepgram_interim_transcription_count}")
            logger.info(f"  Deepgram Is-Final Transcription Count: {deepgram_isfinal_transcription_count}")
            logger.info(f"  First Chunk Sent: {self.format_timestamp(first_chunk_sent)}")
            logger.info(f"  Last Chunk Sent: {self.format_timestamp(last_chunk_sent)}")
            logger.info(f"  First Is-Final Received: {self.format_timestamp(first_is_final)}")
            logger.info(f"  Last Is-Final Received: {self.format_timestamp(last_is_final)}")
            logger.info(f"  TTFB (Time To First Byte): {ttfb:.4f}s" if isinstance(ttfb, (int, float)) else f"  TTFB (Time To First Byte): {ttfb}")
            logger.info(f"  RTF (Real-Time Factor): {rtf:.4f}" if isinstance(rtf, (int, float)) else f"  RTF (Real-Time Factor): {rtf}")
            logger.info("\n")

        return {
            "audio_file": original_audio_url,
            "true_transcription": true_transcription_text,
            "deepgram_transcription": transcription_result,
            "audio_downloaded_successfully": download_success,
            "total_audio_duration_sec": round(total_audio_duration_sec, 4),
            "sent_audio_duration_sec": round(sent_audio_duration_sec, 4) if isinstance(sent_audio_duration_sec, (int, float)) else (str(sent_audio_duration_sec) if sent_audio_duration_sec is not None else "N/A"),
            "num_chunks": num_chunks,
            "deepgram_interim_transcription_count": deepgram_interim_transcription_count,
            "deepgram_isfinal_transcription_count": deepgram_isfinal_transcription_count,
            "first_chunk_sent_time": self.format_timestamp(first_chunk_sent),
            "last_chunk_sent_time": self.format_timestamp(last_chunk_sent),
            "first_is_final_received_time": self.format_timestamp(first_is_final),
            "last_is_final_received_time": self.format_timestamp(last_is_final),
            "ttfb_sec": round(ttfb, 4) if isinstance(ttfb, (int, float)) else (str(ttfb) if ttfb is not None else "N/A"),
            "rtf": round(rtf, 4) if isinstance(rtf, (int, float)) else (str(rtf) if rtf is not None else "N/A")
        }

def get_wav_duration(file_path: str) -> float:
    try:
        with wave.open(file_path, 'rb') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            duration = frames / float(rate)
            return duration
    except wave.Error as e:
        logger.error(f"Error reading WAV file {file_path}: {e}")
        return 0.0
    except FileNotFoundError:
        logger.error(f"File not found during duration check: {file_path}")
        return 0.0
    except Exception as e:
        logger.error(f"An unexpected error occurred while getting WAV duration for {file_path}: {e}")
        return 0.0

async def run_deepgram_processor(audio_items_to_process: List[Dict[str, Any]]):
    logger.info(f"Deepgram Processor: Received {len(audio_items_to_process)} audio items for processing.")
    
    # All configurations are now imported directly from config.py
    config = {
        "deepgram_api_key": DEEPGRAM_API_KEY,
        "deepgram_language": DEEPGRAM_LANGUAGE,
        "deepgram_model": DEEPGRAM_MODEL,
        "deepgram_smart_formatting": DEEPGRAM_SMART_FORMATTING,
        "chunk_duration_ms": DEEPGRAM_CHUNK_DURATION_MS,
        "min_chunk_duration": DEEPGRAM_MIN_CHUNK_DURATION,
        "download_retries": DEEPGRAM_DOWNLOAD_RETRIES,
        "download_timeout": DEEPGRAM_DOWNLOAD_TIMEOUT,
        "max_retries": DEEPGRAM_MAX_RETRIES,
        # Rate limiting and delays removed - no restrictions
        "target_sample_rate": DEEPGRAM_TARGET_SAMPLE_RATE,
        "target_dbfs": DEEPGRAM_TARGET_DBFS,
        "max_parallel_workers": MAX_PARALLEL_WORKERS
    }

    if not config.get("deepgram_api_key"):
        logger.error("DEEPGRAM_API_KEY is not set in config.py. Cannot proceed.")
        return [{'deepgram_transcription': 'Deepgram API key missing'} for _ in audio_items_to_process]

    semaphore = asyncio.Semaphore(config['max_parallel_workers'])
    transcriber = DeepgramTranscriber(config)

    async def sem_process_row(row_data: Dict[str, Any]):
        async with semaphore:
            return await transcriber.process_row(row_data)

    tasks = [sem_process_row(item_data) for item_data in audio_items_to_process]
    all_results = await asyncio.gather(*tqdm(tasks, total=len(tasks), desc="Deepgram Processing"))
    logger.info(f"Deepgram Processor: Completed processing {len(all_results)} audio items.")
    return all_results
