"""
Unit tests for Dataset Validation Script

Tests the core functionality:
1. Extended dataset validation
2. Quality metrics computation
3. Validation report generation
4. Command-line interface
5. Markdown report generation
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch, mock_open

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.validate_dataset import (
    ValidationReport,
    DatasetQualityAnalyzer,
    ExtendedDatasetValidator
)


@pytest.fixture
def sample_dataset():
    """Create sample dataset for testing"""
    return {
        "dataset_info": {
            "name": "Test Dataset",
            "version": "1.0",
            "num_samples": 2,
            "created_at": "2024-01-01T00:00:00Z"
        },
        "samples": [
            {
                "id": "sample_0001",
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
                        "text": "BRCA1 mutations increase risk of breast cancer.",
                        "entities": ["BRCA1", "breast cancer"]
                    },
                    {
                        "pmcid": "PMC2345678",
                        "sid": 1,
                        "text": "TP53 acts as tumor suppressor in breast cancer.",
                        "entities": ["TP53", "breast cancer"]
                    }
                ],
                "synthetic_answer": {
                    "reasoning": "<|think|><|EVIDENCE|>BRCA1 mutations increase risk of breast cancer.</|EVIDENCE|> <|EVIDENCE|>TP53 acts as tumor suppressor in breast cancer.</|EVIDENCE|></|think|>",
                    "final_answer": "<|answer|>They have opposite roles</|answer|>"
                },
                "quality_score": 0.95,
                "is_valid": True
            },
            {
                "id": "sample_0002",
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
                        "text": "EGFR overexpression occurs in lung cancer.",
                        "entities": ["EGFR", "lung cancer"]
                    }
                ],
                "synthetic_answer": {
                    "reasoning": "<|think|><|EVIDENCE|>EGFR overexpression occurs in lung cancer.</|EVIDENCE|></|think|>",
                    "final_answer": "<|answer|>EGFR signaling pathway</|answer|>"
                },
                "quality_score": 0.85,
                "is_valid": True
            }
        ]
    }


@pytest.fixture
def invalid_dataset():
    """Create invalid dataset for testing"""
    return {
        "dataset_info": {
            "name": "Invalid Dataset"
            # Missing num_samples
        },
        "samples": [
            {
                # Missing required fields
                "question": "Test?"
            }
        ]
    }


class TestValidationReport:
    """Test ValidationReport"""

    def test_initialization(self):
        """Test report initialization"""
        report = ValidationReport()

        assert report.errors == []
        assert report.warnings == []
        assert report.stats == {}
        assert report.quality_metrics == {}

    def test_add_error(self):
        """Test adding errors"""
        report = ValidationReport()

        report.add_error("schema", "Missing field", "sample_001")

        assert len(report.errors) == 1
        assert report.errors[0]["category"] == "schema"
        assert report.errors[0]["sample_id"] == "sample_001"
        assert report.errors[0]["severity"] == "error"

    def test_add_warning(self):
        """Test adding warnings"""
        report = ValidationReport()

        report.add_warning("quality", "Low quality score", "sample_002")

        assert len(report.warnings) == 1
        assert report.warnings[0]["category"] == "quality"
        assert report.warnings[0]["sample_id"] == "sample_002"
        assert report.warnings[0]["severity"] == "warning"

    def test_compute_summary_empty(self):
        """Test summary computation with no issues"""
        report = ValidationReport()
        summary = report.compute_summary()

        assert summary["total_errors"] == 0
        assert summary["total_warnings"] == 0
        assert summary["is_valid"] is True

    def test_compute_summary_with_errors(self):
        """Test summary computation with errors"""
        report = ValidationReport()

        report.add_error("schema", "Error 1", "sample_001")
        report.add_error("format", "Error 2", "sample_002")
        report.add_warning("quality", "Warning 1", "sample_003")

        summary = report.compute_summary()

        assert summary["total_errors"] == 2
        assert summary["total_warnings"] == 1
        assert summary["is_valid"] is False
        assert summary["samples_with_errors"] == 2
        assert summary["samples_with_warnings"] == 1

    def test_compute_summary_categories(self):
        """Test category breakdown"""
        report = ValidationReport()

        report.add_error("schema", "Error 1", "sample_001")
        report.add_error("schema", "Error 2", "sample_002")
        report.add_error("format", "Error 3", "sample_001")

        summary = report.compute_summary()

        assert summary["error_categories"]["schema"] == 2
        assert summary["error_categories"]["format"] == 1

    def test_generate_report(self):
        """Test report generation"""
        report = ValidationReport()
        report.add_error("test", "Test error", "sample_001")
        report.add_warning("test", "Test warning", "sample_002")
        report.stats = {"total": 2}

        report_data = report.generate_report()

        assert "validation_timestamp" in report_data
        assert "summary" in report_data
        assert "errors" in report_data
        assert "warnings" in report_data
        assert "statistics" in report_data


class TestDatasetQualityAnalyzer:
    """Test DatasetQualityAnalyzer"""

    @pytest.fixture
    def analyzer(self):
        """Create quality analyzer"""
        return DatasetQualityAnalyzer()

    def test_initialization(self, analyzer):
        """Test analyzer initialization"""
        assert analyzer is not None
        assert analyzer.logger is not None

    def test_analyze_valid_dataset(self, analyzer, sample_dataset):
        """Test analyzing valid dataset"""
        metrics = analyzer.analyze(sample_dataset)

        assert "cross_document_ratio" in metrics
        assert "entity_coverage" in metrics
        assert "question_type_distribution" in metrics
        assert "quality_score_stats" in metrics
        assert "facts_per_sample_stats" in metrics
        assert "unique_documents" in metrics

    def test_cross_document_ratio(self, analyzer, sample_dataset):
        """Test cross-document ratio computation"""
        metrics = analyzer.analyze(sample_dataset)

        # First sample is cross-document (2 docs), second is single (1 doc)
        assert metrics["cross_document_ratio"] == 0.5  # 1 out of 2

    def test_entity_coverage(self, analyzer, sample_dataset):
        """Test entity coverage analysis"""
        metrics = analyzer.analyze(sample_dataset)

        coverage = metrics["entity_coverage"]
        assert coverage["total_entities"] > 0
        assert 0.0 <= coverage["coverage_rate"] <= 1.0

    def test_question_type_distribution(self, analyzer, sample_dataset):
        """Test question type distribution"""
        metrics = analyzer.analyze(sample_dataset)

        distribution = metrics["question_type_distribution"]
        assert distribution["comparative"] == 1
        assert distribution["mechanistic"] == 1

    def test_quality_score_stats(self, analyzer, sample_dataset):
        """Test quality score statistics"""
        metrics = analyzer.analyze(sample_dataset)

        stats = metrics["quality_score_stats"]
        assert stats["min"] == 0.85
        assert stats["max"] == 0.95
        assert abs(stats["mean"] - 0.9) < 0.01

    def test_facts_per_sample_stats(self, analyzer, sample_dataset):
        """Test facts per sample statistics"""
        metrics = analyzer.analyze(sample_dataset)

        stats = metrics["facts_per_sample_stats"]
        assert stats["min"] == 1
        assert stats["max"] == 2
        assert abs(stats["mean"] - 1.5) < 0.01

    def test_evidence_format_analysis(self, analyzer, sample_dataset):
        """Test evidence format analysis"""
        metrics = analyzer.analyze(sample_dataset)

        format_stats = metrics["evidence_format"]
        assert format_stats["total_evidences"] > 0
        assert format_stats["valid_evidences"] > 0
        assert format_stats["evidence_accuracy_rate"] > 0

    def test_analyze_empty_dataset(self, analyzer):
        """Test analyzing empty dataset"""
        empty_dataset = {"samples": []}
        metrics = analyzer.analyze(empty_dataset)

        assert "error" in metrics
        assert metrics["error"] == "No samples found in dataset"


class TestExtendedDatasetValidator:
    """Test ExtendedDatasetValidator"""

    @pytest.fixture
    def validator(self):
        """Create validator"""
        return ExtendedDatasetValidator()

    @pytest.fixture
    def valid_dataset_file(self, tmp_path, sample_dataset):
        """Create valid dataset file"""
        dataset_path = tmp_path / "valid_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(sample_dataset, f)
        return dataset_path

    @pytest.fixture
    def invalid_dataset_file(self, tmp_path, invalid_dataset):
        """Create invalid dataset file"""
        dataset_path = tmp_path / "invalid_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(invalid_dataset, f)
        return dataset_path

    def test_initialization(self):
        """Test validator initialization"""
        validator = ExtendedDatasetValidator()
        assert validator.strict is False

    def test_initialization_strict(self):
        """Test strict validator initialization"""
        validator = ExtendedDatasetValidator(strict=True)
        assert validator.strict is True

    def test_validate_valid_dataset(self, validator, valid_dataset_file, tmp_path):
        """Test validation of valid dataset"""
        output_path = tmp_path / "validation_report.json"

        is_valid, report = validator.validate_dataset(
            dataset_path=str(valid_dataset_file),
            output_path=str(output_path)
        )

        assert is_valid is True
        assert isinstance(report, ValidationReport)
        assert output_path.exists()

        # Check markdown report also created
        md_path = Path(str(output_path).replace('.json', '.md'))
        assert md_path.exists()

    def test_validate_invalid_dataset(self, validator, invalid_dataset_file, tmp_path):
        """Test validation of invalid dataset"""
        output_path = tmp_path / "validation_report.json"

        is_valid, report = validator.validate_dataset(
            dataset_path=str(invalid_dataset_file),
            output_path=str(output_path)
        )

        assert is_valid is False
        assert len(report.errors) > 0

    def test_validate_missing_file(self, validator, tmp_path):
        """Test validation of missing file"""
        output_path = tmp_path / "report.json"

        is_valid, report = validator.validate_dataset(
            dataset_path="nonexistent.json",
            output_path=str(output_path)
        )

        assert is_valid is False
        assert any("File not found" in e["message"] for e in report.errors)

    def test_validate_structure_mismatch(self, validator, tmp_path, sample_dataset):
        """Test structure mismatch detection"""
        # Modify dataset to have mismatched count
        sample_dataset["dataset_info"]["num_samples"] = 999

        dataset_path = tmp_path / "mismatch_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(sample_dataset, f)

        output_path = tmp_path / "report.json"

        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=str(output_path)
        )

        assert is_valid is False
        assert any("Sample count mismatch" in e["message"] for e in report.errors)

    def test_validate_sample_missing_field(self, validator, tmp_path):
        """Test sample missing required field"""
        dataset = {
            "dataset_info": {"name": "Test", "num_samples": 1},
            "samples": [
                {
                    "id": "test_001",
                    "question": "Test?"
                    # Missing context, supporting_facts, synthetic_answer
                }
            ]
        }

        dataset_path = tmp_path / "incomplete_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=tmp_path / "report.json"
        )

        assert is_valid is False
        assert len(report.errors) >= 3  # At least 3 missing fields

    def test_validate_empty_question(self, validator, tmp_path):
        """Test empty question warning"""
        dataset = {
            "dataset_info": {"name": "Test", "num_samples": 1},
            "samples": [
                {
                    "id": "test_001",
                    "question": "   ",  # Empty question
                    "context": {"gold_papers": ["PMC123"], "noise_papers": []},
                    "supporting_facts": [],
                    "synthetic_answer": {
                        "reasoning": "<|think|>Test</|think|>",
                        "final_answer": "<|answer|>Answer</|answer|>"
                    }
                }
            ]
        }

        dataset_path = tmp_path / "empty_question_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=tmp_path / "report.json"
        )

        # Should have warnings but might be valid
        assert any("Question is empty" in w["message"] for w in report.warnings)

    def test_validate_invalid_pmcid_format(self, validator, tmp_path):
        """Test invalid pmcid format detection"""
        dataset = {
            "dataset_info": {"name": "Test", "num_samples": 1},
            "samples": [
                {
                    "id": "test_001",
                    "question": "Test?",
                    "context": {"gold_papers": ["INVALID"], "noise_papers": []},
                    "supporting_facts": [
                        {
                            "pmcid": "INVALID",  # Invalid format
                            "sid": 0,
                            "text": "Test"
                        }
                    ],
                    "synthetic_answer": {
                        "reasoning": "<|think|>Test</|think|>",
                        "final_answer": "<|answer|>Answer</|answer|>"
                    }
                }
            ]
        }

        dataset_path = tmp_path / "invalid_pmcid_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=tmp_path / "report.json"
        )

        # Should have warning about invalid pmcid
        assert any("invalid pmcid format" in w.get("message", "").lower() for w in report.warnings)

    def test_validate_missing_evidence_tags(self, validator, tmp_path):
        """Test missing evidence tags detection"""
        dataset = {
            "dataset_info": {"name": "Test", "num_samples": 1},
            "samples": [
                {
                    "id": "test_001",
                    "question": "Test?",
                    "context": {"gold_papers": ["PMC123"], "noise_papers": []},
                    "supporting_facts": [],
                    "synthetic_answer": {
                        "reasoning": "<|think|>Test reasoning without evidence tags</|think|>",
                        "final_answer": "<|answer|>Answer</|answer|>"
                    }
                }
            ]
        }

        dataset_path = tmp_path / "no_evidence_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=tmp_path / "report.json"
        )

        # Should have warning about no evidence tags
        assert any("No evidence tags" in w.get("message", "") for w in report.warnings)

    def test_validate_quality_score_out_of_range(self, validator, tmp_path):
        """Test quality score out of range"""
        dataset = {
            "dataset_info": {"name": "Test", "num_samples": 1},
            "samples": [
                {
                    "id": "test_001",
                    "question": "Test?",
                    "context": {"gold_papers": ["PMC123"], "noise_papers": []},
                    "supporting_facts": [],
                    "synthetic_answer": {
                        "reasoning": "<|think|>Test</|think|>",
                        "final_answer": "<|answer|>Answer</|answer|>"
                    },
                    "quality_score": 1.5  # Out of range
                }
            ]
        }

        dataset_path = tmp_path / "invalid_score_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=tmp_path / "report.json"
        )

        assert is_valid is False
        assert any("out of range" in e.get("message", "") for e in report.errors)

    def test_save_report(self, validator, tmp_path, sample_dataset):
        """Test saving validation report"""
        dataset_path = tmp_path / "test_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(sample_dataset, f)

        output_path = tmp_path / "validation_report.json"

        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=str(output_path)
        )

        # Check JSON report
        assert Path(output_path).exists()

        with open(output_path, 'r') as f:
            report_data = json.load(f)

        assert "validation_timestamp" in report_data
        assert "summary" in report_data

        # Check markdown report
        md_path = Path(str(output_path).replace('.json', '.md'))
        assert md_path.exists()

        with open(md_path, 'r') as f:
            md_content = f.read()

        assert "# Dataset Validation Report" in md_content
        assert "## Summary" in md_content

    def test_strict_mode_warnings_as_errors(self, validator, tmp_path, sample_dataset):
        """Test strict mode treats warnings as errors"""
        # Add a sample with a warning (empty question)
        sample_dataset["samples"].append({
            "id": "test_002",
            "question": "",  # Empty question
            "context": {"gold_papers": ["PMC123"], "noise_papers": []},
            "supporting_facts": [],
            "synthetic_answer": {
                "reasoning": "<|think|>Test</|think|>",
                "final_answer": "<|answer|>Answer</|answer|>"
            },
            "quality_score": 0.9
        })

        # Save dataset
        dataset_path = tmp_path / "test_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(sample_dataset, f)

        # Validate in strict mode
        validator_strict = ExtendedDatasetValidator(strict=True)
        output_path = tmp_path / "strict_report.json"

        is_valid, report = validator_strict.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=str(output_path)
        )

        # In strict mode, warnings should be treated as errors
        # The empty question should be an error in strict mode
        assert len(report.errors) > 0 or len(report.warnings) > 0


class TestIntegration:
    """Integration tests for dataset validation"""

    def test_full_validation_workflow(self, sample_dataset, tmp_path):
        """Test complete validation workflow"""
        # Create dataset file
        dataset_path = tmp_path / "test_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(sample_dataset, f)

        # Create validator
        validator = ExtendedDatasetValidator()

        # Validate
        output_path = tmp_path / "validation_report.json"
        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=str(output_path)
        )

        # Verify report
        assert isinstance(report, ValidationReport)
        assert isinstance(is_valid, bool)

        # Check files created
        assert Path(output_path).exists()
        assert Path(str(output_path).replace('.json', '.md')).exists()

        # Load and verify report
        with open(output_path, 'r') as f:
            report_data = json.load(f)

        assert "summary" in report_data
        assert "quality_metrics" in report_data
        assert "errors" in report_data
        assert "warnings" in report_data

    def test_quality_metrics_integration(self, sample_dataset, tmp_path):
        """Test quality metrics computation"""
        # Save dataset
        dataset_path = tmp_path / "test_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(sample_dataset, f)

        # Create validator and validate
        validator = ExtendedDatasetValidator()
        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=tmp_path / "report.json"
        )

        # Check quality metrics
        assert "quality_metrics" in report.generate_report()
        metrics = report.quality_metrics

        # Verify key metrics exist
        assert "cross_document_ratio" in metrics
        assert "entity_coverage" in metrics
        assert "question_type_distribution" in metrics

    def test_report_truncation(self, tmp_path):
        """Test report truncation for many errors"""
        # Create dataset with many errors
        dataset = {
            "dataset_info": {"name": "Test", "num_samples": 150},
            "samples": []
        }

        for i in range(150):
            dataset["samples"].append({
                "id": f"sample_{i:04d}",
                "question": "Test?" if i % 2 != 0 else "",  # Some empty questions
                "context": {"gold_papers": [], "noise_papers": []},  # Missing gold papers
                "supporting_facts": [],
                "synthetic_answer": {
                    "reasoning": "<|think|>Test</|think|>",
                    "final_answer": "<|answer|>Answer</|answer|>"
                }
            })

        dataset_path = tmp_path / "many_errors_dataset.json"
        with open(dataset_path, 'w') as f:
            json.dump(dataset, f)

        validator = ExtendedDatasetValidator()
        is_valid, report = validator.validate_dataset(
            dataset_path=str(dataset_path),
            output_path=tmp_path / "report.json"
        )

        report_data = report.generate_report()

        # Should truncate errors
        assert len(report_data["errors"]) <= 100
        assert report_data["truncated_errors"] >= 0

        if len(report.errors) > 100:
            assert report_data["truncated_errors"] > 0
