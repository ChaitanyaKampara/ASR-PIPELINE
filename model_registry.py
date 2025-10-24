"""
Model Registry - Factory pattern for ASR model processors
"""
import asyncio
import logging
import os
import pandas as pd
from typing import List, Dict, Any, Callable, Awaitable, Optional
from abc import ABC, abstractmethod

import config
from config import ASRModel, ProcessingStage

logger = logging.getLogger(__name__)

class BaseModelProcessor(ABC):
    """Abstract base class for all model processors"""
    
    def __init__(self, model: ASRModel, rate_limiter=None):
        self.model = model
        self.rate_limiter = rate_limiter
        self.output_file = self._get_output_file()
    
    @abstractmethod
    async def process_batch(self, audio_items: List[Dict[str, Any]], 
                          batch_size: int, max_parallel_workers: int,
                          enable_resume: bool = True) -> pd.DataFrame:
        """Process a batch of audio items"""
        pass
    
    @abstractmethod
    async def process_all_items(self, audio_items: List[Dict[str, Any]], 
                              enable_resume: bool = True) -> pd.DataFrame:
        """Process all audio items at once"""
        pass
    
    @abstractmethod
    def _get_output_file(self) -> str:
        """Get the output file path for this model"""
        pass
    
    @abstractmethod
    def get_required_columns(self) -> List[str]:
        """Get required columns for this model's output"""
        pass

class DeepgramProcessor(BaseModelProcessor):
    """Deepgram ASR model processor"""
    
    def _get_output_file(self) -> str:
        return config.DEEPGRAM_OUTPUT_EXCEL_FILE
    
    def get_required_columns(self) -> List[str]:
        return ["audio_file", "deepgram_transcription", "overall_processing_latency_sec", 
                "avg_deepgram_chunk_latency_sec", "avg_ttfb_sec", "transcriptions_per_sec", 
                "first_chunk_delay_sec"]
    
    async def process_batch(self, audio_items: List[Dict[str, Any]], 
                          batch_size: int, max_parallel_workers: int,
                          enable_resume: bool = True) -> pd.DataFrame:
        """Process audio items with Deepgram"""
        try:
            # Import here to avoid circular imports
            import deepgram_streaming_processor
            
            # Check for existing results if resume is enabled
            existing_df = None
            if enable_resume and self.output_file and os.path.exists(self.output_file):
                try:
                    existing_df = pd.read_excel(self.output_file)
                    logger.info(f"Found existing Deepgram results: {len(existing_df)} rows")
                except FileNotFoundError:
                    logger.info("No existing Deepgram results found")
            
            # Rate limiting removed - no delays or restrictions
            
            # Process with Deepgram (the existing processor handles batching internally)
            # We pass the current batch of audio_items
            results = await deepgram_streaming_processor.run_deepgram_processor(audio_items)
            
            if results:
                new_df = pd.DataFrame(results)
                
                # Merge with existing results if resuming
                if existing_df is not None:
                    # Remove duplicates based on audio_file
                    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                    combined_df.drop_duplicates(subset=['audio_file'], keep='last', inplace=True)
                    final_df = combined_df
                else:
                    final_df = new_df
                
                # Save results
                final_df.to_excel(self.output_file, index=False)
                logger.info(f"Deepgram processing completed. Results saved to {self.output_file}")
                return final_df
            else:
                logger.warning("No results from Deepgram processing")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error in Deepgram processing: {e}")
            raise

    async def process_all_items(self, audio_items: List[Dict[str, Any]], 
                              enable_resume: bool = True) -> pd.DataFrame:
        """Process all audio items at once"""
        try:
            # Import here to avoid circular imports
            import deepgram_streaming_processor
            
            # Check for existing results if resume is enabled
            existing_df = None
            if enable_resume and self.output_file and os.path.exists(self.output_file):
                try:
                    existing_df = pd.read_excel(self.output_file)
                    logger.info(f"Found existing Deepgram results: {len(existing_df)} rows")
                except FileNotFoundError:
                    logger.info("No existing Deepgram results found")
            
            # Process with Deepgram (the existing processor handles batching internally)
            # We pass the full audio_items list and let the processor handle batching
            results = await deepgram_streaming_processor.run_deepgram_processor(audio_items)
            
            if results:
                new_df = pd.DataFrame(results)
                
                # Merge with existing results if resuming
                if existing_df is not None:
                    # Remove duplicates based on audio_file
                    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                    combined_df.drop_duplicates(subset=['audio_file'], keep='last', inplace=True)
                    final_df = combined_df
                else:
                    final_df = new_df
                
                # Save results
                final_df.to_excel(self.output_file, index=False)
                logger.info(f"Deepgram processing completed. Results saved to {self.output_file}")
                return final_df
            else:
                logger.warning("No results from Deepgram processing")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error in Deepgram processing: {e}")
            raise

class SarvamProcessor(BaseModelProcessor):
    """Sarvam ASR model processor"""
    
    def _get_output_file(self) -> str:
        return config.SARVAM_OUTPUT_EXCEL_FILE
    
    def get_required_columns(self) -> List[str]:
        return ["audio_file", "predicted_transcription_sarvam", "overall_processing_latency_sec", 
                "avg_sarvam_chunk_latency_sec", "avg_ttfb_sec", "transcriptions_per_sec", 
                "first_chunk_delay_sec"]
    
    async def process_batch(self, audio_items: List[Dict[str, Any]], 
                          batch_size: int, max_parallel_workers: int,
                          enable_resume: bool = True) -> pd.DataFrame:
        """Process audio items with Sarvam"""
        try:
            # Import here to avoid circular imports
            import sarvam_streaming_processor
            
            # Check for existing results if resume is enabled
            existing_df = None
            if enable_resume and self.output_file:
                try:
                    existing_df = pd.read_excel(self.output_file)
                    logger.info(f"Found existing Sarvam results: {len(existing_df)} rows")
                except FileNotFoundError:
                    logger.info("No existing Sarvam results found")
            
            # Rate limiting removed - no delays or restrictions
            results = await sarvam_streaming_processor.run_sarvam_processor(audio_items)
            
            if results:
                new_df = pd.DataFrame(results)
                
                # Merge with existing results if resuming
                if existing_df is not None:
                    # Remove duplicates based on audio_file
                    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                    combined_df.drop_duplicates(subset=['audio_file'], keep='last', inplace=True)
                    final_df = combined_df
                else:
                    final_df = new_df
                
                # Save results
                final_df.to_excel(self.output_file, index=False)
                logger.info(f"Sarvam processing completed. Results saved to {self.output_file}")
                return final_df
            else:
                logger.warning("No results from Sarvam processing")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error in Sarvam processing: {e}")
            raise

    async def process_all_items(self, audio_items: List[Dict[str, Any]], 
                              enable_resume: bool = True) -> pd.DataFrame:
        """Process all audio items at once"""
        try:
            # Import here to avoid circular imports
            import sarvam_streaming_processor
            
            # Check for existing results if resume is enabled
            existing_df = None
            if enable_resume and self.output_file:
                try:
                    existing_df = pd.read_excel(self.output_file)
                    logger.info(f"Found existing Sarvam results: {len(existing_df)} rows")
                except FileNotFoundError:
                    logger.info("No existing Sarvam results found")
            
            # Process with Sarvam (the existing processor handles batching internally)
            # We pass the full audio_items list and let the processor handle batching
            results = await sarvam_streaming_processor.run_sarvam_processor(audio_items)
            
            if results:
                new_df = pd.DataFrame(results)
                
                # Merge with existing results if resuming
                if existing_df is not None:
                    # Remove duplicates based on audio_file
                    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                    combined_df.drop_duplicates(subset=['audio_file'], keep='last', inplace=True)
                    final_df = combined_df
                else:
                    final_df = new_df
                
                # Save results
                final_df.to_excel(self.output_file, index=False)
                logger.info(f"Sarvam processing completed. Results saved to {self.output_file}")
                return final_df
            else:
                logger.warning("No results from Sarvam processing")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error in Sarvam processing: {e}")
            raise

class RefinementProcessor:
    """GPT-based refinement processor"""
    
    def __init__(self, model: ASRModel, rate_limiter=None):
        self.model = model
        self.rate_limiter = rate_limiter
        self.output_file = self._get_output_file()
        self.input_file = self._get_input_file()
    
    def _get_input_file(self) -> str:
        if self.model == ASRModel.DEEPGRAM:
            return config.DEEPGRAM_OUTPUT_EXCEL_FILE
        elif self.model == ASRModel.SARVAM:
            return config.SARVAM_OUTPUT_EXCEL_FILE
        else:
            raise ValueError(f"Unknown model for refinement: {self.model}")
    
    def _get_output_file(self) -> str:
        if self.model == ASRModel.DEEPGRAM:
            return config.DEEPGRAM_REFINED_OUTPUT_FILE
        elif self.model == ASRModel.SARVAM:
            return config.SARVAM_REFINED_OUTPUT_FILE
        else:
            raise ValueError(f"Unknown model for refinement: {self.model}")
    
    async def process_refinement(self, enable_resume: bool = True) -> pd.DataFrame:
        """Process GPT refinement for the model's ASR output"""
        try:
            # Check if input file exists
            if not os.path.exists(self.input_file):
                logger.warning(f"Input file {self.input_file} not found for refinement")
                return pd.DataFrame()
            
            # Check for existing refined results
            existing_df = None
            if enable_resume and os.path.exists(self.output_file):
                try:
                    existing_df = pd.read_excel(self.output_file)
                    logger.info(f"Found existing refined results: {len(existing_df)} rows")
                except Exception as e:
                    logger.warning(f"Error reading existing refined results: {e}")
            
            # Import and run appropriate refinement module
            if self.model == ASRModel.DEEPGRAM:
                import GPT4_DEEPGRAM
                # Set environment variables for the refinement module
                os.environ["DEEPGRAM_INPUT_EXCEL_PATH"] = self.input_file
                os.environ["DEEPGRAM_OUTPUT_EXCEL_PATH"] = self.output_file
                await GPT4_DEEPGRAM.main()
            elif self.model == ASRModel.SARVAM:
                import GPT_SARVAM
                # Set environment variables for the refinement module
                os.environ["SARVAM_INPUT_EXCEL_PATH"] = self.input_file
                os.environ["SARVAM_OUTPUT_EXCEL_PATH"] = self.output_file
                await GPT_SARVAM.main()
            
            # Read the refined results
            if os.path.exists(self.output_file):
                refined_df = pd.read_excel(self.output_file)
                logger.info(f"Refinement completed for {self.model.name}. Results saved to {self.output_file}")
                return refined_df
            else:
                logger.warning(f"Refinement output file {self.output_file} not found")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error in refinement processing for {self.model.name}: {e}")
            raise

class MetricsProcessor:
    """Metrics calculation processor"""
    
    def __init__(self, model: ASRModel, rate_limiter=None):
        self.model = model
        self.rate_limiter = rate_limiter
        self.output_file = self._get_metrics_output_file()
        self.input_file = self._get_refined_input_file()
    
    def _get_refined_input_file(self) -> str:
        if self.model == ASRModel.DEEPGRAM:
            return config.DEEPGRAM_REFINED_OUTPUT_FILE
        elif self.model == ASRModel.SARVAM:
            return config.SARVAM_REFINED_OUTPUT_FILE
        else:
            raise ValueError(f"Unknown model for metrics: {self.model}")
    
    def _get_metrics_output_file(self) -> str:
        if self.model == ASRModel.DEEPGRAM:
            return config.DEEPGRAM_METRICS_REPORT_FILE
        elif self.model == ASRModel.SARVAM:
            return config.SARVAM_METRICS_REPORT_FILE
        else:
            raise ValueError(f"Unknown model for metrics: {self.model}")
    
    async def process_metrics(self, enable_resume: bool = True) -> pd.DataFrame:
        """Calculate metrics for the model's refined output"""
        try:
            # Check if input file exists
            if not os.path.exists(self.input_file):
                logger.warning(f"Input file {self.input_file} not found for metrics calculation")
                return pd.DataFrame()
            
            # Import metrics calculator
            import metrics_calculator
            
            # Get column mappings
            columns = config.COLUMN_MAPPINGS[self.model]
            
            # Read input data
            df_input = pd.read_excel(self.input_file)
            
            # Calculate metrics
            metrics_df = await metrics_calculator.calculate_and_save_metrics(
                df=df_input,
                output_excel_path=self.output_file,
                ground_truth_col=columns["ground_truth"],
                system_transcript_col=columns["refined_transcript"]
            )
            
            logger.info(f"Metrics calculation completed for {self.model.name}. Results saved to {self.output_file}")
            return metrics_df
            
        except Exception as e:
            logger.error(f"Error in metrics calculation for {self.model.name}: {e}")
            raise

class ModelRegistry:
    """Registry for all model processors"""
    
    _processors = {
        ASRModel.DEEPGRAM: DeepgramProcessor,
        ASRModel.SARVAM: SarvamProcessor,
    }
    
    @classmethod
    def get_processor(cls, model: ASRModel, rate_limiter=None) -> BaseModelProcessor:
        """Get a processor instance for the specified model"""
        if model not in cls._processors:
            raise ValueError(f"Unknown model: {model}")
        
        processor_class = cls._processors[model]
        return processor_class(model, rate_limiter)
    
    @classmethod
    def get_refinement_processor(cls, model: ASRModel, rate_limiter=None) -> RefinementProcessor:
        """Get a refinement processor instance for the specified model"""
        return RefinementProcessor(model, rate_limiter)
    
    @classmethod
    def get_metrics_processor(cls, model: ASRModel, rate_limiter=None) -> MetricsProcessor:
        """Get a metrics processor instance for the specified model"""
        return MetricsProcessor(model, rate_limiter)
    
    @classmethod
    def get_available_models(cls) -> List[ASRModel]:
        """Get list of available models"""
        return list(cls._processors.keys())
    
    @classmethod
    def register_processor(cls, model: ASRModel, processor_class: type):
        """Register a new processor class for a model"""
        cls._processors[model] = processor_class 