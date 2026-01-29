"""
Unit tests for Dataset Exporter

Tests the core functionality:
1. Dataset export to JSON
2. Statistics generation
3. Train/validation/test splitting
4. Dataset validation
5. Format validation
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from data.dataset_exporter import (
    DatasetExporter,
    DatasetSplitter,
    DatasetValidator,
    DatasetStatistics,
    DatasetSplit
)


@pytest.fixture
def sample_samples():
    """Create sample dataset for testing"""
    return [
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
                "reasoning": "<|think|><|EVIDENCE|>BRCA1 mutations increase risk.</|EVIDENCE|></|think|>",
                "final_answer": "<|answer|>Test answer</|answer|>"
            },
            "quality_score": 0.95,
            "is_valid": True,
            "relations": []
        },
        {
            "question": "What is the mechanism of EGFR in lung cancer?",
            "question_type": "mechanistic",
            "entities": [
                {"text": "EGFR", "type": "GP"},
                {"text": "lung cancer", "type": "DS"}
            ],
            "context": {
                "gold_papers": ["PMC3456789"],
                "noise_papers": [],
                "documents": {}
            },
            "supporting_facts": [
                {
                    "pmcid": "PMC3456789",
                    "sid": 0,
                    "text": "EGFR overexpression occurs in lung cancer."
                }
            ],
            "synthetic_answer": {
                "reasoning": "<|think|><|EVIDENCE|>EGFR overexpression occurs.</|EVIDENCE|></|think|>",
                "final_answer": "<|answer|>Mechanism answer</|answer|>"
            },
            "quality_score": 0.85,
            "is_valid": True,
            "relations": []
        }
    ]


@pytest.fixture
def exporter():
    """Create dataset exporter"""
    return DatasetExporter()


class TestDatasetExporter:
    """Test DatasetExporter"""

    def test_initialization(self):
        """Test exporter initialization"""
        exporter = DatasetExporter()
        assert exporter.ensure_ascii is False
        assert exporter.indent == 2

    def test_initialization_custom_params(self):
        """Test exporter with custom parameters"""
        exporter = DatasetExporter(ensure_ascii=True, indent=4)
        assert exporter.ensure_ascii is True
        assert exporter.indent == 4

    def test_export_dataset(self, exporter, sample_samples, tmp_path):
        """Test exporting dataset to JSON"""
        output_path = tmp_path / "test_dataset.json"

        exporter.export_dataset(
            samples=sample_samples,
            output_path=str(output_path)
        )

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'r') as f:
            dataset = json.load(f)

        assert "dataset_info" in dataset
        assert "statistics" in dataset
        assert "samples" in dataset
        assert dataset["dataset_info"]["num_samples"] == 2

    def test_export_dataset_with_metadata(self, exporter, sample_samples, tmp_path):
        """Test exporting dataset with metadata"""
        output_path = tmp_path / "test_dataset_metadata.json"

        metadata = {
            "author": "Test Author",
            "description": "Test dataset"
        }

        exporter.export_dataset(
            samples=sample_samples,
            output_path=str(output_path),
            metadata=metadata
        )

        # Load and verify
        with open(output_path, 'r') as f:
            dataset = json.load(f)

        assert "metadata" in dataset
        assert dataset["metadata"]["author"] == "Test Author"

    def test_export_statistics(self, exporter, sample_samples, tmp_path):
        """Test exporting statistics"""
        output_path = tmp_path / "test_statistics.json"

        stats = exporter.export_statistics(
            samples=sample_samples,
            output_path=str(output_path)
        )

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'r') as f:
            stats_data = json.load(f)

        assert stats_data["total_samples"] == 2
        assert stats_data["valid_samples"] == 2
        assert stats_data["invalid_samples"] == 0

        # Verify returned stats object
        assert isinstance(stats, DatasetStatistics)
        assert stats.total_samples == 2
        assert stats.valid_samples == 2

    def test_validate_samples_valid(self, exporter, sample_samples):
        """Test validation of valid samples"""
        # Should not raise error
        exporter._validate_samples(sample_samples)

    def test_validate_samples_missing_field(self, exporter, tmp_path):
        """Test validation detects missing fields"""
        invalid_samples = [
            {
                "question": "Test?",
                # Missing "context", "supporting_facts", "synthetic_answer"
            }
        ]

        with pytest.raises(ValueError, match="missing required field"):
            exporter._validate_samples(invalid_samples)

    def test_validate_samples_invalid_context(self, exporter, tmp_path):
        """Test validation detects invalid context"""
        invalid_samples = [
            {
                "question": "Test?",
                "context": {},  # Missing gold_papers and noise_papers
                "supporting_facts": [],
                "synthetic_answer": {
                    "reasoning": "<|think|>Test</|think|>",
                    "final_answer": "<|answer|>Answer</|answer|>"
                }
            }
        ]

        with pytest.raises(ValueError, match="invalid context format"):
            exporter._validate_samples(invalid_samples)

    def test_validate_samples_empty(self, exporter, tmp_path):
        """Test validation rejects empty samples"""
        with pytest.raises(ValueError, match="Samples list is empty"):
            exporter._validate_samples([])

    def test_generate_statistics(self, exporter, sample_samples):
        """Test statistics generation"""
        stats = exporter._generate_statistics(sample_samples)

        assert stats.total_samples == 2
        assert stats.valid_samples == 2
        assert stats.invalid_samples == 0
        assert abs(stats.avg_quality_score - 0.9) < 0.001  # Floating point tolerance
        assert stats.question_types == {"comparative": 1, "mechanistic": 1}
        assert stats.num_documents == 3
        assert stats.avg_facts_per_sample == 1.5  # (2 + 1) / 2
        assert stats.cross_document_samples == 1  # First sample
        assert stats.single_document_samples == 1  # Second sample

    def test_statistics_to_dict(self, exporter, sample_samples):
        """Test converting statistics to dictionary"""
        stats = exporter._generate_statistics(sample_samples)
        stats_dict = exporter._statistics_to_dict(stats)

        assert stats_dict["total_samples"] == 2
        assert stats_dict["valid_samples"] == 2
        assert "question_types" in stats_dict
        assert "entity_types" in stats_dict


class TestDatasetSplitter:
    """Test DatasetSplitter"""

    def test_initialization(self):
        """Test splitter initialization"""
        splitter = DatasetSplitter()
        assert splitter.train_ratio == 0.8
        assert splitter.val_ratio == 0.1
        assert splitter.test_ratio == 0.1
        assert splitter.random_seed == 42

    def test_initialization_custom_ratios(self):
        """Test splitter with custom ratios"""
        splitter = DatasetSplitter(
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
            random_seed=123
        )

        assert splitter.train_ratio == 0.7
        assert splitter.val_ratio == 0.2
        assert splitter.test_ratio == 0.1
        assert splitter.random_seed == 123

    def test_initialization_invalid_ratios(self):
        """Test splitter with invalid ratios"""
        with pytest.raises(ValueError, match="Ratios must sum to 1.0"):
            DatasetSplitter(
                train_ratio=0.5,
                val_ratio=0.3,
                test_ratio=0.3  # Sum = 1.1
            )

    def test_random_split(self, sample_samples):
        """Test random split without stratification"""
        splitter = DatasetSplitter(
            train_ratio=0.5,
            val_ratio=0.25,
            test_ratio=0.25,
            random_seed=42
        )

        train, val, test = splitter.split(sample_samples)

        # Check split sizes (with 2 samples: 1 train, 1 val/test)
        assert len(train.samples) >= 0
        assert len(val.samples) >= 0
        assert len(test.samples) >= 0
        assert len(train.samples) + len(val.samples) + len(test.samples) == 2

        # Check split names
        assert train.name == "train"
        assert val.name == "val"
        assert test.name == "test"

    def test_stratified_split(self, sample_samples):
        """Test stratified split by question_type"""
        splitter = DatasetSplitter(
            train_ratio=0.5,
            val_ratio=0.25,
            test_ratio=0.25,
            random_seed=42
        )

        train, val, test = splitter.split(sample_samples, stratify_by="question_type")

        # Verify splits exist
        assert isinstance(train, DatasetSplit)
        assert isinstance(val, DatasetSplit)
        assert isinstance(test, DatasetSplit)

        # Verify all samples are distributed
        total = len(train.samples) + len(val.samples) + len(test.samples)
        assert total == 2

    def test_split_reproducibility(self, sample_samples):
        """Test that split is reproducible with same seed"""
        splitter1 = DatasetSplitter(random_seed=42)
        splitter2 = DatasetSplitter(random_seed=42)

        train1, _, _ = splitter1.split(sample_samples)
        train2, _, _ = splitter2.split(sample_samples)

        # Should have same samples
        assert len(train1.samples) == len(train2.samples)

    def test_save_splits(self, sample_samples, tmp_path):
        """Test saving splits to files"""
        splitter = DatasetSplitter(random_seed=42)
        train, val, test = splitter.split(sample_samples)

        output_dir = tmp_path / "splits"
        splitter.save_splits((train, val, test), str(output_dir))

        # Check files exist
        assert (output_dir / "train.json").exists()
        assert (output_dir / "val.json").exists()
        assert (output_dir / "test.json").exists()
        assert (output_dir / "split_metadata.json").exists()

        # Verify metadata
        with open(output_dir / "split_metadata.json", 'r') as f:
            metadata = json.load(f)

        assert metadata["train_ratio"] == 0.8
        assert metadata["val_ratio"] == 0.1
        assert metadata["test_ratio"] == 0.1
        assert metadata["random_seed"] == 42

    def test_split_statistics(self, sample_samples):
        """Test that splits have statistics"""
        splitter = DatasetSplitter()
        train, val, test = splitter.split(sample_samples)

        # Statistics should be generated
        assert train.statistics is not None
        assert val.statistics is not None
        assert test.statistics is not None

        # Check train statistics
        assert isinstance(train.statistics, DatasetStatistics)
        assert train.statistics.total_samples == len(train.samples)


class TestDatasetValidator:
    """Test DatasetValidator"""

    @pytest.fixture
    def valid_dataset(self, tmp_path, sample_samples):
        """Create a valid dataset file for testing"""
        dataset_path = tmp_path / "valid_dataset.json"

        dataset = {
            "dataset_info": {
                "name": "Test Dataset",
                "version": "1.0",
                "num_samples": len(sample_samples)
            },
            "samples": sample_samples,
            "statistics": {
                "total_samples": len(sample_samples),
                "valid_samples": len(sample_samples),
                "invalid_samples": 0
            }
        }

        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        return dataset_path

    @pytest.fixture
    def invalid_dataset(self, tmp_path):
        """Create an invalid dataset file for testing"""
        dataset_path = tmp_path / "invalid_dataset.json"

        # Missing 'dataset_info'
        dataset = {
            "samples": [
                {
                    "question": "Test?"
                    # Missing other required fields
                }
            ]
        }

        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        return dataset_path

    def test_initialization(self):
        """Test validator initialization"""
        validator = DatasetValidator()
        assert validator is not None

    def test_validate_valid_dataset(self, valid_dataset):
        """Test validation of valid dataset"""
        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset(str(valid_dataset))

        assert is_valid is True
        assert len(errors) == 0

    def test_validate_invalid_dataset(self, invalid_dataset):
        """Test validation of invalid dataset"""
        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset(str(invalid_dataset))

        assert is_valid is False
        assert len(errors) > 0

    def test_validate_missing_file(self):
        """Test validation of missing file"""
        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset("nonexistent.json")

        assert is_valid is False
        assert any("File not found" in e for e in errors)

    def test_validate_invalid_json(self, tmp_path):
        """Test validation of invalid JSON"""
        invalid_path = tmp_path / "invalid.json"

        with open(invalid_path, 'w') as f:
            f.write("{ invalid json")

        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset(str(invalid_path))

        assert is_valid is False
        assert any("Invalid JSON" in e for e in errors)

    def test_validate_samples_missing_field(self, tmp_path):
        """Test validation detects missing fields in samples"""
        dataset_path = tmp_path / "test_dataset.json"

        dataset = {
            "dataset_info": {"name": "Test"},
            "samples": [
                {
                    "question": "Test?"
                    # Missing required fields
                }
            ]
        }

        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset(str(dataset_path))

        assert is_valid is False
        assert any("missing field" in e for e in errors)

    def test_validate_samples_invalid_context(self, tmp_path):
        """Test validation detects invalid context format"""
        dataset_path = tmp_path / "test_dataset.json"

        dataset = {
            "dataset_info": {"name": "Test"},
            "samples": [
                {
                    "question": "Test?",
                    "context": "not a dict",  # Invalid format
                    "supporting_facts": [],
                    "synthetic_answer": {
                        "reasoning": "<|think|>Test</|think|>",
                        "final_answer": "<|answer|>Test</|answer|>"
                    }
                }
            ]
        }

        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset(str(dataset_path))

        assert is_valid is False
        assert any("'context' must be a dictionary" in e for e in errors)

    def test_validate_statistics_missing_field(self, tmp_path):
        """Test validation detects missing statistics fields"""
        dataset_path = tmp_path / "test_dataset.json"

        dataset = {
            "dataset_info": {"name": "Test"},
            "samples": [],
            "statistics": {
                "total_samples": 0
                # Missing 'valid_samples' and 'invalid_samples'
            }
        }

        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset(str(dataset_path))

        assert is_valid is False
        assert any("missing field" in e for e in errors)


class TestDatasetStatistics:
    """Test DatasetStatistics dataclass"""

    def test_creation(self):
        """Test creating statistics object"""
        stats = DatasetStatistics(
            total_samples=100,
            valid_samples=95,
            invalid_samples=5,
            avg_quality_score=0.92,
            question_types={"comparative": 50, "mechanistic": 30, "validation": 20},
            entity_types={"GP": 150, "DS": 80},
            num_documents=50,
            avg_facts_per_sample=3.5,
            cross_document_samples=80,
            single_document_samples=20
        )

        assert stats.total_samples == 100
        assert stats.valid_samples == 95
        assert stats.invalid_samples == 5
        assert stats.avg_quality_score == 0.92
        assert stats.question_types["comparative"] == 50
        assert stats.cross_document_samples == 80

    def test_optional_fields(self):
        """Test statistics with optional fields"""
        stats = DatasetStatistics(
            total_samples=10,
            valid_samples=10,
            invalid_samples=0,
            avg_quality_score=0.9,
            question_types={},
            entity_types={},
            num_documents=5,
            avg_facts_per_sample=2.0,
            cross_document_samples=8,
            single_document_samples=2,
            total_entities=20,
            total_relations=15,
            avg_entities_per_sample=2.0,
            avg_relations_per_sample=1.5
        )

        assert stats.total_entities == 20
        assert stats.total_relations == 15
        assert stats.avg_entities_per_sample == 2.0


class TestDatasetSplit:
    """Test DatasetSplit dataclass"""

    def test_creation(self):
        """Test creating split object"""
        split = DatasetSplit(
            name="train",
            samples=[{"sample": 1}, {"sample": 2}],
            statistics=None
        )

        assert split.name == "train"
        assert len(split.samples) == 2
        assert split.statistics is None

    def test_with_statistics(self):
        """Test split with statistics"""
        stats = DatasetStatistics(
            total_samples=2,
            valid_samples=2,
            invalid_samples=0,
            avg_quality_score=0.9,
            question_types={},
            entity_types={},
            num_documents=1,
            avg_facts_per_sample=2.0,
            cross_document_samples=1,
            single_document_samples=1
        )

        split = DatasetSplit(
            name="train",
            samples=[{"sample": 1}],
            statistics=stats
        )

        assert split.statistics is not None
        assert split.statistics.total_samples == 2


class TestIntegration:
    """Integration tests for dataset export"""

    def test_full_export_workflow(self, sample_samples, tmp_path):
        """Test complete export workflow"""
        # Export dataset
        exporter = DatasetExporter()
        dataset_path = tmp_path / "dataset.json"
        exporter.export_dataset(sample_samples, str(dataset_path))

        # Export statistics
        stats_path = tmp_path / "statistics.json"
        stats = exporter.export_statistics(sample_samples, str(stats_path))

        # Split dataset
        splitter = DatasetSplitter(random_seed=42)
        train, val, test = splitter.split(sample_samples)

        # Save splits
        splits_dir = tmp_path / "splits"
        splitter.save_splits((train, val, test), str(splits_dir))

        # Validate dataset
        validator = DatasetValidator()
        is_valid, errors = validator.validate_dataset(str(dataset_path))

        # Verify complete workflow
        assert dataset_path.exists()
        assert stats_path.exists()
        assert (splits_dir / "train.json").exists()
        assert is_valid is True
        assert len(errors) == 0
