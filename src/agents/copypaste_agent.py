"""
CopyPaste Data Synthesis Agent

Main orchestrator for the 6-phase data synthesis pipeline.
Integrates all components into an end-to-end automated workflow.

Usage:
    from src.agents.copypaste_agent import CopyPasteAgent

    agent = CopyPasteAgent(
        annotations_path="annotations/JSON/ner_rel_fulltext_full.json",
        api_key="your-api-key"
    )

    # Generate single sample
    result = agent.run(sample_id="sample_001")

    # Generate batch
    results = agent.batch_generate(
        num_samples=100,
        output_dir="data/interim/"
    )
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from src.agents.kg_builder import KnowledgeGraphBuilder
from src.graph.synthesis_graph import SynthesisGraph, create_initial_state


@dataclass
class SynthesisResult:
    """Result of data synthesis for a single sample"""
    sample_id: str
    is_valid: bool
    state: Dict[str, Any]
    error: Optional[str] = None

    @property
    def question(self) -> Optional[str]:
        """Get question from result"""
        return self.state.get("question")

    @property
    def answer(self) -> Optional[Dict]:
        """Get synthetic answer from result"""
        return self.state.get("synthetic_answer")

    @property
    def quality_score(self) -> Optional[float]:
        """Get quality score from result"""
        quality_results = self.state.get("quality_results")
        return quality_results.get("overall_score") if quality_results else None

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary"""
        return {
            "sample_id": self.sample_id,
            "is_valid": self.is_valid,
            "state": self.state,
            "error": self.error,
            "question": self.question,
            "answer": self.answer,
            "quality_score": self.quality_score
        }


@dataclass
class BatchResults:
    """Results of batch synthesis"""
    total_samples: int
    valid_samples: int
    failed_samples: int
    results: List[SynthesisResult]
    start_time: str
    end_time: str

    @property
    def success_rate(self) -> float:
        """Calculate success rate"""
        return self.valid_samples / self.total_samples if self.total_samples > 0 else 0.0

    @property
    def duration_seconds(self) -> float:
        """Calculate batch duration in seconds"""
        start = datetime.fromisoformat(self.start_time)
        end = datetime.fromisoformat(self.end_time)
        return (end - start).total_seconds()

    def get_valid_results(self) -> List[SynthesisResult]:
        """Get only valid results"""
        return [r for r in self.results if r.is_valid]

    def get_failed_results(self) -> List[SynthesisResult]:
        """Get only failed results"""
        return [r for r in self.results if not r.is_valid]


class CopyPasteAgent:
    """
    Main orchestrator for CopyPaste data synthesis

    Integrates all 6 phases:
    1. Entity-Aware Knowledge Graph Builder
    2. Entity-Driven Question Generator
    3. Document Retriever with Noise Injection
    4. Supporting Fact Extractor
    5. CopyPaste Answer Generator
    6. Multi-Dimensional Quality Controller

    Features:
    - End-to-end automated synthesis
    - Error handling and retry logic
    - State persistence and recovery
    - Batch generation with progress tracking
    - Statistics and monitoring
    """

    def __init__(
        self,
        annotations_path: str = "annotations/JSON/ner_rel_fulltext_full.json",
        api_key: Optional[str] = None,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4/",
        model: str = "glm-4-plus",
        checkpoint_path: Optional[str] = None,
        log_level: str = "INFO"
    ):
        """
        Initialize CopyPaste agent

        Args:
            annotations_path: Path to annotations JSON
            api_key: LLM API key (uses config if None)
            base_url: API base URL
            model: Model name
            checkpoint_path: Optional checkpoint database path
            log_level: Logging level
        """
        # Setup logging
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        # Setup handler
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            ))
            self.logger.addHandler(handler)

        # Load secrets if needed
        if not api_key:
            from config.secrets import get_secret
            api_key = get_secret("zhipu_api_key")

        # Initialize knowledge graph builder
        self.kg_builder = KnowledgeGraphBuilder(annotations_path)
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.checkpoint_path = checkpoint_path

        # Statistics
        self.stats = {
            "total_attempted": 0,
            "total_success": 0,
            "total_failed": 0,
            "last_sample_id": None
        }

        self.logger.info("CopyPaste Agent initialized")

    def build_knowledge_graph(self) -> None:
        """Build knowledge graph (must be called before run/batch_generate)"""
        self.logger.info("Building knowledge graph...")
        self.kg_builder.build()
        self.logger.info("Knowledge graph built successfully")

    def run(
        self,
        sample_id: str,
        resume_from_checkpoint: bool = False
    ) -> SynthesisResult:
        """
        Run complete synthesis pipeline for a single sample

        Args:
            sample_id: Sample identifier
            resume_from_checkpoint: Whether to resume from checkpoint

        Returns:
            SynthesisResult object
        """
        self.logger.info(f"Starting synthesis for {sample_id}")

        # Validate knowledge graph is built
        if not self.kg_builder.entity_index or not self.kg_builder.cross_doc_chains:
            raise RuntimeError("Knowledge graph not built. Call build_knowledge_graph() first.")

        # Create synthesis graph
        synthesis_graph = SynthesisGraph(
            kg_builder=self.kg_builder,
            api_key=self.api_key,
            model=self.model,
            checkpoint_path=self.checkpoint_path
        )

        # Compile graph
        compiled_graph = synthesis_graph.compile()

        # Create initial state
        initial_state = create_initial_state(sample_id)

        # Configure
        config = {"configurable": {"thread_id": sample_id}}

        try:
            # Run pipeline
            if resume_from_checkpoint:
                self.logger.info(f"Resuming from checkpoint for {sample_id}")

            final_state = compiled_graph.invoke(initial_state, config)

            # Update statistics
            self.stats["total_attempted"] += 1
            if final_state.get("is_valid"):
                self.stats["total_success"] += 1
            else:
                self.stats["total_failed"] += 1

            self.stats["last_sample_id"] = sample_id

            # Create result
            result = SynthesisResult(
                sample_id=sample_id,
                is_valid=final_state.get("is_valid", False),
                state=final_state,
                error=None
            )

            self.logger.info(f"✓ Synthesis complete for {sample_id}: {result.is_valid}")

            return result

        except Exception as e:
            self.logger.error(f"✗ Synthesis failed for {sample_id}: {e}")

            self.stats["total_attempted"] += 1
            self.stats["total_failed"] += 1

            # Create failed result
            result = SynthesisResult(
                sample_id=sample_id,
                is_valid=False,
                state=initial_state,
                error=str(e)
            )

            return result

    def batch_generate(
        self,
        num_samples: int = 100,
        output_dir: str = "data/interim/",
        save_interval: int = 10,
        resume_from: Optional[str] = None
    ) -> BatchResults:
        """
        Generate multiple samples in batch

        Args:
            num_samples: Number of samples to generate
            output_dir: Output directory for samples
            save_interval: Save results every N samples
            resume_from: Resume from specific sample ID (for recovery)

        Returns:
            BatchResults object
        """
        self.logger.info(f"Starting batch generation: {num_samples} samples")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        results = []
        failed_samples = []

        start_time = datetime.now().isoformat()

        # Determine starting sample number
        start_num = 1
        if resume_from:
            # Extract number from sample_id (e.g., "sample_0042" -> 42)
            import re
            match = re.search(r'(\d+)', resume_from)
            if match:
                start_num = int(match.group(1)) + 1

        # Generate samples
        for i in range(start_num, start_num + num_samples):
            sample_id = f"sample_{i:04d}"

            self.logger.info(f"Generating {sample_id} ({i-start_num+1}/{num_samples})")

            # Run synthesis
            result = self.run(sample_id)

            results.append(result)

            # Save valid samples
            if result.is_valid:
                self._save_sample(result, output_path)
            else:
                failed_samples.append({
                    "sample_id": sample_id,
                    "error": result.error
                })

            # Periodic save
            if i % save_interval == 0:
                self._save_batch_checkpoint(results, output_path)
                self.logger.info(f"Checkpoint saved: {i}/{num_samples} samples processed")

        end_time = datetime.now().isoformat()

        # Create batch results
        valid_count = sum(1 for r in results if r.is_valid)

        batch_results = BatchResults(
            total_samples=len(results),
            valid_samples=valid_count,
            failed_samples=len(results) - valid_count,
            results=results,
            start_time=start_time,
            end_time=end_time
        )

        # Save final results
        self._save_batch_summary(batch_results, output_path)

        self.logger.info(
            f"✓ Batch generation complete: "
            f"{batch_results.valid_samples}/{batch_results.total_samples} valid "
            f"({batch_results.success_rate:.1%} success rate)"
        )

        return batch_results

    def resume(self, sample_id: str) -> SynthesisResult:
        """
        Resume synthesis from checkpoint

        Args:
            sample_id: Sample ID to resume

        Returns:
            SynthesisResult object
        """
        self.logger.info(f"Resuming synthesis from checkpoint for {sample_id}")
        return self.run(sample_id, resume_from_checkpoint=True)

    def _save_sample(self, result: SynthesisResult, output_dir: Path) -> None:
        """Save individual sample to JSON"""
        sample_path = output_dir / f"{result.sample_id}.json"

        with open(sample_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    def _save_batch_checkpoint(self, results: List[SynthesisResult], output_dir: Path) -> None:
        """Save batch checkpoint"""
        checkpoint_path = output_dir / "batch_checkpoint.json"

        data = {
            "num_samples": len(results),
            "sample_ids": [r.sample_id for r in results],
            "timestamp": datetime.now().isoformat()
        }

        with open(checkpoint_path, 'w') as f:
            json.dump(data, f, indent=2)

    def _save_batch_summary(self, batch_results: BatchResults, output_dir: Path) -> None:
        """Save batch summary"""
        summary_path = output_dir / "batch_summary.json"

        # Convert results to serializable format
        results_data = [r.to_dict() for r in batch_results.results]

        summary = {
            "batch_info": {
                "total_samples": batch_results.total_samples,
                "valid_samples": batch_results.valid_samples,
                "failed_samples": batch_results.failed_samples,
                "success_rate": batch_results.success_rate,
                "start_time": batch_results.start_time,
                "end_time": batch_results.end_time,
                "duration_seconds": batch_results.duration_seconds
            },
            "agent_stats": self.stats,
            "samples": results_data
        }

        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Batch summary saved to {summary_path}")

    def export_valid_dataset(
        self,
        batch_results: BatchResults,
        output_path: str = "data/final/copypaste_training_dataset.json"
    ) -> None:
        """
        Export only valid samples as training dataset

        Args:
            batch_results: Batch generation results
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Filter valid results
        valid_samples = [r.to_dict() for r in batch_results.get_valid_results()]

        # Create dataset
        dataset = {
            "dataset_info": {
                "name": "Europe PMC CopyPaste Reasoning Dataset",
                "version": "1.0",
                "num_samples": len(valid_samples),
                "created_at": datetime.now().isoformat(),
                "source_corpus": "Europe PMC Full Text Corpus",
                "task": "Reasoning with CopyPaste for RAG"
            },
            "samples": valid_samples
        }

        with open(output_path, 'w') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        self.logger.info(f"✓ Exported {len(valid_samples)} valid samples to {output_path}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get agent statistics"""
        return self.stats.copy()


if __name__ == "__main__":
    # Test the agent
    print("🚀 Initializing CopyPaste Agent...")

    agent = CopyPasteAgent(
        annotations_path="annotations/JSON/ner_rel_fulltext_full.json"
    )

    # Build knowledge graph
    print("\n🔧 Building knowledge graph...")
    agent.build_knowledge_graph()

    # Generate single sample
    print("\n🎯 Generating single sample...")
    result = agent.run(sample_id="test_001")

    print(f"\n{'='*60}")
    print("Result:")
    print('='*60)
    print(f"Sample ID: {result.sample_id}")
    print(f"Valid: {result.is_valid}")
    print(f"Question: {result.question}")
    print(f"Quality Score: {result.quality_score}")

    if result.error:
        print(f"Error: {result.error}")

    print(f"\nStatistics:")
    stats = agent.get_statistics()
    print(f"  Total Attempted: {stats['total_attempted']}")
    print(f"  Total Success: {stats['total_success']}")
    print(f"  Total Failed: {stats['total_failed']}")
