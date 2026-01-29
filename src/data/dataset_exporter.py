#!/usr/bin/env python3
"""
Dataset Exporter for CopyPaste Training Data

Handles exporting synthesized samples to various formats:
- JSON dataset export
- Statistics generation
- Train/validation/test splits
- Format validation

Usage:
    from src.data.dataset_exporter import DatasetExporter, DatasetSplitter

    # Export complete dataset
    exporter = DatasetExporter()
    exporter.export_dataset(
        samples=samples,
        output_path="data/copypaste_training_dataset.json"
    )

    # Create train/val/test splits
    splitter = DatasetSplitter(
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1
    )
    splits = splitter.split(samples)
    splitter.save_splits(splits, output_dir="data/splits")
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime
from collections import Counter
import logging

from src.utils.logger import get_logger


@dataclass
class DatasetStatistics:
    """Statistics about the dataset"""
    total_samples: int
    valid_samples: int
    invalid_samples: int
    avg_quality_score: float
    question_types: Dict[str, int]
    entity_types: Dict[str, int]
    num_documents: int
    avg_facts_per_sample: float
    cross_document_samples: int
    single_document_samples: int

    # Additional metrics
    total_entities: int = 0
    total_relations: int = 0
    avg_entities_per_sample: float = 0.0
    avg_relations_per_sample: float = 0.0


@dataclass
class DatasetSplit:
    """A dataset split (train/val/test)"""
    name: str
    samples: List[Dict[str, Any]]
    statistics: DatasetStatistics


class DatasetExporter:
    """
    Export synthesized dataset to various formats

    Features:
    - JSON export with proper formatting
    - Statistics generation
    - Data validation
    - Metadata preservation
    """

    def __init__(self, ensure_ascii: bool = False, indent: int = 2):
        """
        Initialize dataset exporter

        Args:
            ensure_ascii: Whether to escape non-ASCII characters in JSON
            indent: JSON indentation level
        """
        self.ensure_ascii = ensure_ascii
        self.indent = indent
        self.logger = get_logger()

    def export_dataset(
        self,
        samples: List[Dict[str, Any]],
        output_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Export dataset to JSON file

        Args:
            samples: List of sample dictionaries
            output_path: Path to output JSON file
            metadata: Optional metadata to include
        """
        self.logger.info(
            f"Exporting {len(samples)} samples to {output_path}",
            num_samples=len(samples)
        )

        # Validate samples
        self._validate_samples(samples)

        # Generate statistics
        stats = self._generate_statistics(samples)

        # Create dataset structure
        dataset = {
            "dataset_info": {
                "name": "Europe PMC CopyPaste Reasoning Dataset",
                "version": "1.0",
                "created_at": datetime.now().isoformat(),
                "num_samples": len(samples),
                "num_valid": stats.valid_samples,
                "num_invalid": stats.invalid_samples,
                "avg_quality_score": stats.avg_quality_score
            },
            "statistics": self._statistics_to_dict(stats),
            "samples": samples
        }

        # Add metadata if provided
        if metadata:
            dataset["metadata"] = metadata

        # Ensure output directory exists
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Write to file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=self.indent, ensure_ascii=self.ensure_ascii)

        self.logger.info(
            f"Dataset exported successfully",
            output_path=str(output_path),
            file_size_mb=output_path.stat().st_size / (1024 * 1024)
        )

    def export_statistics(
        self,
        samples: List[Dict[str, Any]],
        output_path: str
    ) -> DatasetStatistics:
        """
        Generate and export dataset statistics

        Args:
            samples: List of sample dictionaries
            output_path: Path to output statistics JSON file

        Returns:
            DatasetStatistics object
        """
        stats = self._generate_statistics(samples)

        # Create statistics report
        report = {
            "generated_at": datetime.now().isoformat(),
            "total_samples": stats.total_samples,
            "valid_samples": stats.valid_samples,
            "invalid_samples": stats.invalid_samples,
            "avg_quality_score": stats.avg_quality_score,
            "question_types": stats.question_types,
            "entity_types": stats.entity_types,
            "num_documents": stats.num_documents,
            "avg_facts_per_sample": stats.avg_facts_per_sample,
            "cross_document_samples": stats.cross_document_samples,
            "single_document_samples": stats.single_document_samples,
            "total_entities": stats.total_entities,
            "total_relations": stats.total_relations,
            "avg_entities_per_sample": stats.avg_entities_per_sample,
            "avg_relations_per_sample": stats.avg_relations_per_sample
        }

        # Write to file
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=self.indent, ensure_ascii=self.ensure_ascii)

        self.logger.info(f"Statistics exported to {output_path}")

        return stats

    def _validate_samples(self, samples: List[Dict[str, Any]]) -> None:
        """
        Validate sample format

        Args:
            samples: List of sample dictionaries

        Raises:
            ValueError: If validation fails
        """
        if not samples:
            raise ValueError("Samples list is empty")

        required_fields = ["question", "context", "supporting_facts", "synthetic_answer"]

        for i, sample in enumerate(samples):
            # Check required fields
            for field in required_fields:
                if field not in sample:
                    raise ValueError(f"Sample {i} missing required field: {field}")

            # Validate context
            context = sample["context"]
            if "gold_papers" not in context or "noise_papers" not in context:
                raise ValueError(f"Sample {i} has invalid context format")

            # Validate supporting facts
            facts = sample["supporting_facts"]
            if not isinstance(facts, list):
                raise ValueError(f"Sample {i} supporting_facts must be a list")

            for j, fact in enumerate(facts):
                if "pmcid" not in fact or "text" not in fact:
                    raise ValueError(f"Sample {i} fact {j} missing required fields")

            # Validate synthetic answer
            answer = sample["synthetic_answer"]
            if "reasoning" not in answer or "final_answer" not in answer:
                raise ValueError(f"Sample {i} synthetic_answer missing required fields")

    def _generate_statistics(self, samples: List[Dict[str, Any]]) -> DatasetStatistics:
        """
        Generate dataset statistics

        Args:
            samples: List of sample dictionaries

        Returns:
            DatasetStatistics object
        """
        total_samples = len(samples)
        valid_samples = sum(1 for s in samples if s.get("is_valid", True))
        invalid_samples = total_samples - valid_samples

        # Quality scores
        quality_scores = [
            s.get("quality_score", 0.0)
            for s in samples
            if s.get("quality_score") is not None
        ]
        avg_quality_score = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

        # Question types
        question_types = Counter()
        for s in samples:
            q_type = s.get("question_type", "unknown")
            question_types[q_type] += 1

        # Entity types
        entity_types = Counter()
        total_entities = 0
        for s in samples:
            entities = s.get("entities", [])
            for entity in entities:
                entity_type = entity.get("type", "unknown")
                entity_types[entity_type] += 1
                total_entities += 1

        # Documents
        all_pmcids = set()
        for s in samples:
            context = s.get("context", {})
            gold_papers = context.get("gold_papers", [])
            all_pmcids.update(gold_papers)

        num_documents = len(all_pmcids)

        # Supporting facts
        total_facts = sum(len(s.get("supporting_facts", [])) for s in samples)
        avg_facts_per_sample = total_facts / total_samples if total_samples > 0 else 0.0

        # Cross-document vs single-document
        cross_doc_count = 0
        for s in samples:
            facts = s.get("supporting_facts", [])
            pmcids = set(f.get("pmcid") for f in facts)
            if len(pmcids) >= 2:
                cross_doc_count += 1

        # Relations
        total_relations = sum(
            len(s.get("relations", []))
            for s in samples
        )

        return DatasetStatistics(
            total_samples=total_samples,
            valid_samples=valid_samples,
            invalid_samples=invalid_samples,
            avg_quality_score=avg_quality_score,
            question_types=dict(question_types),
            entity_types=dict(entity_types),
            num_documents=num_documents,
            avg_facts_per_sample=avg_facts_per_sample,
            cross_document_samples=cross_doc_count,
            single_document_samples=total_samples - cross_doc_count,
            total_entities=total_entities,
            total_relations=total_relations,
            avg_entities_per_sample=total_entities / total_samples if total_samples > 0 else 0.0,
            avg_relations_per_sample=total_relations / total_samples if total_samples > 0 else 0.0
        )

    def _statistics_to_dict(self, stats: DatasetStatistics) -> Dict[str, Any]:
        """Convert DatasetStatistics to dictionary"""
        return {
            "total_samples": stats.total_samples,
            "valid_samples": stats.valid_samples,
            "invalid_samples": stats.invalid_samples,
            "avg_quality_score": stats.avg_quality_score,
            "question_types": stats.question_types,
            "entity_types": stats.entity_types,
            "num_documents": stats.num_documents,
            "avg_facts_per_sample": stats.avg_facts_per_sample,
            "cross_document_samples": stats.cross_document_samples,
            "single_document_samples": stats.single_document_samples,
            "total_entities": stats.total_entities,
            "total_relations": stats.total_relations,
            "avg_entities_per_sample": stats.avg_entities_per_sample,
            "avg_relations_per_sample": stats.avg_relations_per_sample
        }


class DatasetSplitter:
    """
    Split dataset into train/validation/test sets

    Features:
    - Stratified splitting
    - Random seed for reproducibility
    - Save splits to separate files
    - Export split metadata
    """

    def __init__(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42
    ):
        """
        Initialize dataset splitter

        Args:
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
            random_seed: Random seed for reproducibility

        Raises:
            ValueError: If ratios don't sum to 1.0
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"Ratios must sum to 1.0: "
                f"train={train_ratio}, val={val_ratio}, test={test_ratio}"
            )

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        self.logger = get_logger()

    def split(
        self,
        samples: List[Dict[str, Any]],
        stratify_by: Optional[str] = None
    ) -> Tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
        """
        Split dataset into train/val/test sets

        Args:
            samples: List of sample dictionaries
            stratify_by: Field to stratify by (e.g., "question_type")

        Returns:
            Tuple of (train_split, val_split, test_split)
        """
        self.logger.info(
            f"Splitting {len(samples)} samples",
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            stratify_by=stratify_by
        )

        # Set random seed for reproducibility
        random.seed(self.random_seed)

        if stratify_by:
            splits = self._stratified_split(samples, stratify_by)
        else:
            splits = self._random_split(samples)

        train_split, val_split, test_split = splits

        # Generate statistics for each split
        train_stats = self._generate_split_statistics(train_split.samples)
        val_stats = self._generate_split_statistics(val_split.samples)
        test_stats = self._generate_split_statistics(test_split.samples)

        train_split.statistics = train_stats
        val_split.statistics = val_stats
        test_split.statistics = test_stats

        self.logger.info(
            f"Split complete: train={len(train_split.samples)}, "
            f"val={len(val_split.samples)}, test={len(test_split.samples)}"
        )

        return train_split, val_split, test_split

    def save_splits(
        self,
        splits: Tuple[DatasetSplit, DatasetSplit, DatasetSplit],
        output_dir: str
    ) -> None:
        """
        Save splits to separate files

        Args:
            splits: Tuple of (train_split, val_split, test_split)
            output_dir: Directory to save split files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for split in splits:
            # Save samples
            split_path = output_dir / f"{split.name}.json"

            dataset = {
                "split_info": {
                    "name": split.name,
                    "num_samples": len(split.samples),
                    "created_at": datetime.now().isoformat()
                },
                "statistics": self._statistics_to_dict(split.statistics),
                "samples": split.samples
            }

            with open(split_path, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, indent=2, ensure_ascii=False)

            self.logger.info(f"Saved {split.name} split to {split_path}")

        # Save split metadata
        metadata = {
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
            "random_seed": self.random_seed,
            "train_samples": len(splits[0].samples),
            "val_samples": len(splits[1].samples),
            "test_samples": len(splits[2].samples),
            "created_at": datetime.now().isoformat()
        }

        metadata_path = output_dir / "split_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Saved split metadata to {metadata_path}")

    def _random_split(
        self,
        samples: List[Dict[str, Any]]
    ) -> Tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
        """Random split without stratification"""
        shuffled = samples.copy()
        random.shuffle(shuffled)

        n_train = int(len(shuffled) * self.train_ratio)
        n_val = int(len(shuffled) * self.val_ratio)

        train_samples = shuffled[:n_train]
        val_samples = shuffled[n_train:n_train + n_val]
        test_samples = shuffled[n_train + n_val:]

        train_split = DatasetSplit(name="train", samples=train_samples, statistics=None)
        val_split = DatasetSplit(name="val", samples=val_samples, statistics=None)
        test_split = DatasetSplit(name="test", samples=test_samples, statistics=None)

        return train_split, val_split, test_split

    def _stratified_split(
        self,
        samples: List[Dict[str, Any]],
        stratify_by: str
    ) -> Tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
        """Stratified split by specified field"""
        # Group by stratification field
        groups = {}
        for sample in samples:
            key = sample.get(stratify_by, "unknown")
            if key not in groups:
                groups[key] = []
            groups[key].append(sample)

        # Split each group
        train_samples = []
        val_samples = []
        test_samples = []

        for key, group_samples in groups.items():
            random.shuffle(group_samples)

            n_train = int(len(group_samples) * self.train_ratio)
            n_val = int(len(group_samples) * self.val_ratio)

            train_samples.extend(group_samples[:n_train])
            val_samples.extend(group_samples[n_train:n_train + n_val])
            test_samples.extend(group_samples[n_train + n_val:])

        train_split = DatasetSplit(name="train", samples=train_samples, statistics=None)
        val_split = DatasetSplit(name="val", samples=val_samples, statistics=None)
        test_split = DatasetSplit(name="test", samples=test_samples, statistics=None)

        return train_split, val_split, test_split

    def _generate_split_statistics(self, samples: List[Dict[str, Any]]) -> DatasetStatistics:
        """Generate statistics for a split"""
        exporter = DatasetExporter()
        return exporter._generate_statistics(samples)

    def _statistics_to_dict(self, stats: DatasetStatistics) -> Dict[str, Any]:
        """Convert statistics to dictionary"""
        return {
            "total_samples": stats.total_samples,
            "valid_samples": stats.valid_samples,
            "invalid_samples": stats.invalid_samples,
            "avg_quality_score": stats.avg_quality_score,
            "question_types": stats.question_types,
            "entity_types": stats.entity_types,
            "num_documents": stats.num_documents,
            "avg_facts_per_sample": stats.avg_facts_per_sample,
            "cross_document_samples": stats.cross_document_samples,
            "single_document_samples": stats.single_document_samples
        }


class DatasetValidator:
    """
    Validate dataset format and quality

    Features:
    - Schema validation
    - Format checking
    - Quality metrics
    - Error reporting
    """

    def __init__(self):
        """Initialize dataset validator"""
        self.logger = get_logger()

    def validate_dataset(
        self,
        dataset_path: str
    ) -> Tuple[bool, List[str]]:
        """
        Validate dataset file

        Args:
            dataset_path: Path to dataset JSON file

        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        self.logger.info(f"Validating dataset: {dataset_path}")

        errors = []

        try:
            # Load dataset
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)

            # Validate structure
            if "dataset_info" not in dataset:
                errors.append("Missing 'dataset_info' field")

            if "samples" not in dataset:
                errors.append("Missing 'samples' field")
            else:
                # Validate samples
                sample_errors = self._validate_samples_dataset(dataset["samples"])
                errors.extend(sample_errors)

            # Validate statistics if present
            if "statistics" in dataset:
                stats_errors = self._validate_statistics(dataset["statistics"])
                errors.extend(stats_errors)

        except FileNotFoundError:
            errors.append(f"File not found: {dataset_path}")
        except json.JSONDecodeError as e:
            errors.append(f"Invalid JSON: {e}")
        except Exception as e:
            errors.append(f"Validation error: {e}")

        is_valid = len(errors) == 0

        if is_valid:
            self.logger.info("Dataset validation passed")
        else:
            self.logger.warning(
                f"Dataset validation failed: {len(errors)} errors",
                errors=errors
            )

        return is_valid, errors

    def _validate_samples_dataset(self, samples: List[Dict]) -> List[str]:
        """Validate samples in dataset"""
        errors = []

        if not isinstance(samples, list):
            errors.append("'samples' must be a list")
            return errors

        if not samples:
            errors.append("'samples' list is empty")
            return errors

        # Validate first 100 samples (for performance)
        for i, sample in enumerate(samples[:100]):
            try:
                # Check required fields
                required = ["question", "context", "supporting_facts", "synthetic_answer"]
                for field in required:
                    if field not in sample:
                        errors.append(f"Sample {i} missing field: {field}")

                # Validate question
                if "question" in sample and not isinstance(sample["question"], str):
                    errors.append(f"Sample {i} 'question' must be a string")

                # Validate context
                if "context" in sample:
                    context = sample["context"]
                    if not isinstance(context, dict):
                        errors.append(f"Sample {i} 'context' must be a dictionary")
                    else:
                        if "gold_papers" not in context:
                            errors.append(f"Sample {i} 'context' missing 'gold_papers'")
                        if "noise_papers" not in context:
                            errors.append(f"Sample {i} 'context' missing 'noise_papers'")

                # Validate supporting_facts
                if "supporting_facts" in sample:
                    facts = sample["supporting_facts"]
                    if not isinstance(facts, list):
                        errors.append(f"Sample {i} 'supporting_facts' must be a list")

                # Validate synthetic_answer
                if "synthetic_answer" in sample:
                    answer = sample["synthetic_answer"]
                    if not isinstance(answer, dict):
                        errors.append(f"Sample {i} 'synthetic_answer' must be a dictionary")
                    else:
                        if "reasoning" not in answer:
                            errors.append(f"Sample {i} 'synthetic_answer' missing 'reasoning'")
                        if "final_answer" not in answer:
                            errors.append(f"Sample {i} 'synthetic_answer' missing 'final_answer'")

            except Exception as e:
                errors.append(f"Sample {i} validation error: {e}")

        return errors

    def _validate_statistics(self, stats: Dict) -> List[str]:
        """Validate statistics field"""
        errors = []

        required_stats = [
            "total_samples",
            "valid_samples",
            "invalid_samples"
        ]

        for stat in required_stats:
            if stat not in stats:
                errors.append(f"Statistics missing field: {stat}")

        return errors


if __name__ == "__main__":
    # Test dataset exporter
    print("Testing DatasetExporter...")

    # Create mock samples
    mock_samples = [
        {
            "question": "How do BRCA1 and TP53 differ in breast cancer?",
            "question_type": "comparative",
            "entities": [
                {"text": "BRCA1", "type": "GP"},
                {"text": "TP53", "type": "GP"},
                {"text": "breast cancer", "type": "DS"}
            ],
            "context": {
                "gold_papers": ["PMC1234567", "PMC2345678"],
                "noise_papers": ["PMC3456789"],
                "documents": {}
            },
            "supporting_facts": [
                {
                    "pmcid": "PMC1234567",
                    "sid": 0,
                    "text": "BRCA1 mutations increase risk of breast cancer."
                },
                {
                    "pmcid": "PMC2345678",
                    "sid": 1,
                    "text": "TP53 acts as tumor suppressor in breast cancer."
                }
            ],
            "synthetic_answer": {
                "reasoning": "<|think|><|EVIDENCE|>BRCA1 mutations increase risk.</|EVIDENCE|> <|EVIDENCE|>TP53 acts as tumor suppressor.</|EVIDENCE|></|think|>",
                "final_answer": "<|answer|>They have opposite roles</|answer|>"
            },
            "quality_score": 0.95,
            "is_valid": True,
            "relations": []
        }
    ]

    # Export dataset
    exporter = DatasetExporter()
    exporter.export_dataset(
        samples=mock_samples,
        output_path="data/test_dataset.json"
    )

    # Export statistics
    stats = exporter.export_statistics(
        samples=mock_samples,
        output_path="data/test_statistics.json"
    )

    print(f"✓ Exported {stats.total_samples} samples")
    print(f"✓ Statistics: valid={stats.valid_samples}, avg_quality={stats.avg_quality_score:.2f}")

    # Test splitter
    print("\nTesting DatasetSplitter...")
    splitter = DatasetSplitter(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )

    # Create more mock samples
    more_samples = mock_samples * 10

    train, val, test = splitter.split(more_samples)
    print(f"✓ Train: {len(train.samples)}, Val: {len(val.samples)}, Test: {len(test.samples)}")

    # Test validator
    print("\nTesting DatasetValidator...")
    validator = DatasetValidator()
    is_valid, errors = validator.validate_dataset("data/test_dataset.json")
    print(f"✓ Validation: {'PASSED' if is_valid else 'FAILED'}")
    if errors:
        print(f"  Errors: {errors[:3]}")  # Show first 3 errors

    print("\n✓ All tests complete")
