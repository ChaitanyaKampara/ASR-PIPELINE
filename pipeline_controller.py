"""
Main Pipeline Controller - Orchestrates ASR, Refinement, and Metrics Pipeline
"""
import asyncio
import logging
import os
import pandas as pd
import time
from typing import List, Dict, Any, Optional
from collections import deque
import math

import config
from config import ASRModel, ProcessingStage, ENABLE_ASR, ENABLE_REFINEMENT, ENABLE_METRICS
from model_registry import ModelRegistry

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Rate limiting removed - no delays or restrictions

class PipelineController:
    """Main controller for the ASR pipeline"""
    
    def __init__(self, 
                 input_file: str = None,
                 models: List[ASRModel] = None,
                 enable_asr: bool = None,
                 enable_refinement: bool = None,
                 enable_metrics: bool = None,
                 max_parallel_workers: int = None,
                 batch_size: int = None,
                 request_limit: int = None,
                 request_limit_period: int = None,
                 enable_resume: bool = None):
        """
        Initialize the pipeline controller
        
        Args:
            input_file: Path to input Excel file
            models: List of models to process
            enable_asr: Whether to run ASR processing
            enable_refinement: Whether to run refinement processing
            enable_metrics: Whether to run metrics calculation
            max_parallel_workers: Maximum parallel workers for batch processing
            batch_size: Size of batches for processing
            request_limit: Not used (rate limiting removed)
            request_limit_period: Not used (rate limiting removed)
            enable_resume: Whether to enable resume functionality
        """
        # Use provided values or defaults from config
        self.input_file = input_file or config.INPUT_EXCEL_FILE
        self.models = models or [ASRModel.DEEPGRAM]  # Default to Deepgram
        self.enable_asr = enable_asr if enable_asr is not None else ENABLE_ASR
        self.enable_refinement = enable_refinement if enable_refinement is not None else ENABLE_REFINEMENT
        self.enable_metrics = enable_metrics if enable_metrics is not None else ENABLE_METRICS
        self.max_parallel_workers = max_parallel_workers or config.MAX_PARALLEL_WORKERS
        self.batch_size = batch_size or config.BATCH_SIZE
        self.request_limit = request_limit or config.REQUEST_LIMIT
        self.request_limit_period = request_limit_period or config.REQUEST_LIMIT_PERIOD_SECONDS
        self.enable_resume = enable_resume if enable_resume is not None else config.ENABLE_RESUME
        
        # Rate limiting removed - no delays or restrictions
        
        # Validate inputs
        self._validate_inputs()
    
    def _validate_inputs(self):
        """Validate input parameters"""
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"Input file not found: {self.input_file}")
        
        if not self.models:
            raise ValueError("At least one model must be specified")
        
        for model in self.models:
            if model not in ModelRegistry.get_available_models():
                raise ValueError(f"Unknown model: {model}")
        
        if self.max_parallel_workers < 1:
            raise ValueError("max_parallel_workers must be at least 1")
        
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
    
    def _load_input_data(self) -> List[Dict[str, Any]]:
        """Load input data from Excel file"""
        try:
            df = pd.read_excel(self.input_file)
            logger.info(f"Loaded {len(df)} audio items from {self.input_file}")
            
            # Validate required columns
            required_columns = ['audio_file', 'true_transcription']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Convert to list of dictionaries
            audio_items = df.to_dict(orient='records')
            return audio_items
            
        except Exception as e:
            logger.error(f"Error loading input data: {e}")
            raise
    
    def _create_batches(self, items: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Create batches from items"""
        batches = []
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            batches.append(batch)
        return batches
    
    async def _process_batch_with_resume(self, 
                                       processor, 
                                       batch: List[Dict[str, Any]], 
                                       stage: ProcessingStage) -> pd.DataFrame:
        """Process a batch with resume functionality"""
        if not self.enable_resume:
            # Process entire batch without resume
            if stage == ProcessingStage.ASR:
                return await processor.process_batch(
                    batch, self.batch_size, self.max_parallel_workers, enable_resume=False
                )
            elif stage == ProcessingStage.REFINEMENT:
                return await processor.process_refinement(enable_resume=False)
            elif stage == ProcessingStage.METRICS:
                return await processor.process_metrics(enable_resume=False)
        
        # With resume enabled, check existing results
        existing_results = set()
        if stage == ProcessingStage.ASR and os.path.exists(processor.output_file):
            try:
                existing_df = pd.read_excel(processor.output_file)
                existing_results = set(existing_df['audio_file'].tolist())
                logger.info(f"Found {len(existing_results)} existing results for {processor.model.name}")
            except Exception as e:
                logger.warning(f"Error reading existing results: {e}")
        
        # Filter out already processed items
        if stage == ProcessingStage.ASR:
            unprocessed_batch = [item for item in batch if item['audio_file'] not in existing_results]
            if not unprocessed_batch:
                logger.info(f"All items in batch already processed for {processor.model.name}")
                return pd.read_excel(processor.output_file)
            
            logger.info(f"Processing {len(unprocessed_batch)} new items out of {len(batch)} total for {processor.model.name}")
            return await processor.process_batch(
                unprocessed_batch, self.batch_size, self.max_parallel_workers, enable_resume=True
            )
        else:
            # For refinement and metrics, process all (resume is handled internally)
            if stage == ProcessingStage.REFINEMENT:
                return await processor.process_refinement(enable_resume=True)
            elif stage == ProcessingStage.METRICS:
                return await processor.process_metrics(enable_resume=True)
    
    async def _process_all_items_with_resume(self, 
                                            processor, 
                                            items: List[Dict[str, Any]], 
                                            stage: ProcessingStage) -> pd.DataFrame:
        """Process all items with resume functionality"""
        if not self.enable_resume:
            # Process all items without resume
            if stage == ProcessingStage.ASR:
                return await processor.process_all_items(items, enable_resume=False)
            elif stage == ProcessingStage.REFINEMENT:
                return await processor.process_refinement(enable_resume=False)
            elif stage == ProcessingStage.METRICS:
                return await processor.process_metrics(enable_resume=False)
        
        # With resume enabled, check existing results
        existing_results = set()
        if stage == ProcessingStage.ASR and os.path.exists(processor.output_file):
            try:
                existing_df = pd.read_excel(processor.output_file)
                existing_results = set(existing_df['audio_file'].tolist())
                logger.info(f"Found {len(existing_results)} existing results for {processor.model.name}")
            except Exception as e:
                logger.warning(f"Error reading existing results: {e}")
        
        # Filter out already processed items
        if stage == ProcessingStage.ASR:
            unprocessed_items = [item for item in items if item['audio_file'] not in existing_results]
            if not unprocessed_items:
                logger.info(f"All items already processed for {processor.model.name}")
                return pd.read_excel(processor.output_file)
            
            logger.info(f"Processing {len(unprocessed_items)} new items out of {len(items)} total for {processor.model.name}")
            return await processor.process_all_items(unprocessed_items, enable_resume=True)
        else:
            # For refinement and metrics, process all (resume is handled internally)
            if stage == ProcessingStage.REFINEMENT:
                return await processor.process_refinement(enable_resume=True)
            elif stage == ProcessingStage.METRICS:
                return await processor.process_metrics(enable_resume=True)
    
    async def run_asr_stage(self) -> Dict[ASRModel, pd.DataFrame]:
        """Run ASR processing stage"""
        if not self.enable_asr:
            logger.info("Skipping ASR processing stage")
            return {}
        
        logger.info("=== Starting ASR Processing Stage ===")
        
        # Load input data
        audio_items = self._load_input_data()
        
        results = {}
        
        # Process models sequentially
        for model in self.models:
            logger.info(f"Processing with {model.name} model...")
            
            # Get processor for this model
            processor = ModelRegistry.get_processor(model, None)
            
            try:
                # Process all items at once (like the original pipeline)
                # The processor handles batching internally
                result = await self._process_all_items_with_resume(
                    processor, audio_items, ProcessingStage.ASR
                )
                if not result.empty:
                    results[model] = result
                    logger.info(f"Completed ASR processing for {model.name}: {len(result)} results")
                else:
                    logger.warning(f"No results for {model.name}")
            except Exception as e:
                logger.error(f"Error processing {model.name}: {e}")
                continue
        
        logger.info("=== ASR Processing Stage Completed ===")
        return results
    
    async def run_refinement_stage(self) -> Dict[ASRModel, pd.DataFrame]:
        """Run refinement processing stage"""
        if not self.enable_refinement:
            logger.info("Skipping refinement processing stage")
            return {}
        
        logger.info("=== Starting Refinement Processing Stage ===")
        
        results = {}
        
        # Process models sequentially
        for model in self.models:
            logger.info(f"Running refinement for {model.name}...")
            
            # Get refinement processor for this model
            processor = ModelRegistry.get_refinement_processor(model, None)
            
            try:
                result = await self._process_batch_with_resume(
                    processor, [], ProcessingStage.REFINEMENT
                )
                if not result.empty:
                    results[model] = result
                    logger.info(f"Completed refinement for {model.name}: {len(result)} results")
                else:
                    logger.warning(f"No refinement results for {model.name}")
            except Exception as e:
                logger.error(f"Error in refinement for {model.name}: {e}")
                continue
        
        logger.info("=== Refinement Processing Stage Completed ===")
        return results
    
    async def run_metrics_stage(self) -> Dict[ASRModel, pd.DataFrame]:
        """Run metrics calculation stage"""
        if not self.enable_metrics:
            logger.info("Skipping metrics calculation stage")
            return {}
        
        logger.info("=== Starting Metrics Calculation Stage ===")
        
        results = {}
        
        # Process models sequentially
        for model in self.models:
            logger.info(f"Calculating metrics for {model.name}...")
            
            # Get metrics processor for this model
            processor = ModelRegistry.get_metrics_processor(model, None)
            
            try:
                result = await self._process_batch_with_resume(
                    processor, [], ProcessingStage.METRICS
                )
                if not result.empty:
                    results[model] = result
                    logger.info(f"Completed metrics for {model.name}: {len(result)} results")
                else:
                    logger.warning(f"No metrics results for {model.name}")
            except Exception as e:
                logger.error(f"Error in metrics for {model.name}: {e}")
                continue
        
        logger.info("=== Metrics Calculation Stage Completed ===")
        return results
    
    async def run_pipeline(self) -> Dict[str, Dict[ASRModel, pd.DataFrame]]:
        """
        Run the complete pipeline
        
        Returns:
            Dictionary with results for each stage
        """
        logger.info("=== Starting ASR Pipeline ===")
        logger.info(f"Input file: {self.input_file}")
        logger.info(f"Models: {[model.name for model in self.models]}")
        logger.info(f"Max parallel workers: {self.max_parallel_workers}")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Request limit: {self.request_limit} per {self.request_limit_period}s")
        logger.info(f"Resume enabled: {self.enable_resume}")
        
        start_time = time.time()
        
        try:
            # Run ASR stage
            asr_results = await self.run_asr_stage()
            
            # Run refinement stage
            refinement_results = await self.run_refinement_stage()
            
            # Run metrics stage
            metrics_results = await self.run_metrics_stage()
            
            end_time = time.time()
            total_time = end_time - start_time
            
            logger.info("=== Pipeline Completed Successfully ===")
            logger.info(f"Total execution time: {total_time:.2f} seconds")
            
            return {
                "asr": asr_results,
                "refinement": refinement_results,
                "metrics": metrics_results
            }
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise

async def run_pipeline(
    input_file: str = None,
    models: List[ASRModel] = None,
    enable_asr: bool = None,
    enable_refinement: bool = None,
    enable_metrics: bool = None,
    max_parallel_workers: int = None,
    batch_size: int = None,
    request_limit: int = None,
    request_limit_period: int = None,
    enable_resume: bool = None
) -> Dict[str, Dict[ASRModel, pd.DataFrame]]:
    """
    Main function to run the ASR pipeline
    
    Args:
        input_file: Path to input Excel file
        models: List of models to process
        enable_asr: Whether to run ASR processing
        enable_refinement: Whether to run refinement processing
        enable_metrics: Whether to run metrics calculation
        max_parallel_workers: Maximum parallel workers for batch processing
        batch_size: Size of batches for processing
                    request_limit: Not used (rate limiting removed)
            request_limit_period: Not used (rate limiting removed)
        enable_resume: Whether to enable resume functionality
    
    Returns:
        Dictionary with results for each stage
    """
    controller = PipelineController(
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
    
    return await controller.run_pipeline()

if __name__ == "__main__":
    # Example usage
    async def main():
        try:
            results = await run_pipeline(
                input_file="input.xlsx",
                models=[ASRModel.DEEPGRAM, ASRModel.SARVAM],
                enable_asr=True,
                enable_refinement=False,
                enable_metrics=False,
                max_parallel_workers=5,
                batch_size=10,
                request_limit=100,
                request_limit_period=60,
                enable_resume=True
            )
            print("Pipeline completed successfully!")
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
    
    asyncio.run(main()) 