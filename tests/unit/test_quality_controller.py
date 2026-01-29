"""
Unit tests for Quality Controller

Tests the core functionality:
1. Cross-document validation
2. Entity coverage validation
3. Minimization validation
4. Evidence copy validation
5. Overall quality assessment
6. Export functionality
"""

import pytest
from unittest.mock import Mock, patch

from src.agents.quality_controller import (
    QualityController,
    ValidationResult,
    QualityMetrics,
    ValidationIssue,
    ValidationStatus
)
from src.agents.doc_retriever import RetrievedContext
from src.agents.fact_extractor import SupportingFact, MinimizationResult
from src.agents.answer_generator import SyntheticAnswer


@pytest.fixture
def sample_question():
    """Sample question"""
    return "How do BRCA1 and TP53 differ in their roles in breast cancer?"


@pytest.fixture
def sample_entities():
    """Sample entities"""
    return ["BRCA1", "TP53", "breast cancer"]


@pytest.fixture
def sample_context():
    """Sample retrieved context"""
    return RetrievedContext(
        question="Test question?",
        entities=["BRCA1", "TP53"],
        gold_papers=["PMC1234567", "PMC2345678"],
        gold_documents={},
        noise_papers=["PMC3456789"],
        noise_documents={},
        all_papers=["PMC1234567", "PMC2345678", "PMC3456789"],
        noise_strategy="jaccard_similarity",
        gold_paper_stats={},
        noise_paper_stats={}
    )


@pytest.fixture
def sample_supporting_facts():
    """Sample supporting facts"""
    return [
        SupportingFact(
            pmcid="PMC1234567",
            sid=0,
            text="BRCA1 is associated with breast cancer risk.",
            entities=["BRCA1", "breast cancer"],
            has_relation=True
        ),
        SupportingFact(
            pmcid="PMC2345678",
            sid=1,
            text="TP53 acts as a tumor suppressor in breast cancer.",
            entities=["TP53", "breast cancer"],
            has_relation=True
        )
    ]


@pytest.fixture
def sample_answer():
    """Sample synthetic answer"""
    return SyntheticAnswer(
        question="Test?",
        reasoning="<|think|><|EVIDENCE|>BRCA1 is associated with breast cancer risk.</|EVIDENCE|></|think|>",
        final_answer="<|answer|>Test answer</|answer|>",
        supporting_facts=[]
    )


class TestQualityController:
    """Test Quality Controller"""

    def test_initialization(self):
        """Test controller initialization"""
        controller = QualityController()

        assert controller.min_pmcids == 2
        assert controller.min_entity_coverage == 1.0
        assert controller.min_evidence_match_rate == 0.95

    def test_initialization_custom_params(self):
        """Test controller with custom parameters"""
        controller = QualityController(
            min_pmcids=3,
            min_entity_coverage=0.8,
            min_evidence_match_rate=0.9
        )

        assert controller.min_pmcids == 3
        assert controller.min_entity_coverage == 0.8
        assert controller.min_evidence_match_rate == 0.9

    def test_validate_cross_document_passed(
        self,
        sample_question,
        sample_context,
        sample_supporting_facts
    ):
        """Test cross-document validation - passed"""
        controller = QualityController()

        result = controller._validate_cross_document(
            sample_question,
            sample_context,
            sample_supporting_facts
        )

        assert result["passed"] is True
        assert result["num_pmcids_in_facts"] == 2
        assert result["min_required"] == 2

    def test_validate_cross_document_failed(self, sample_question):
        """Test cross-document validation - failed"""
        controller = QualityController()

        # Context with only 1 gold paper
        context = RetrievedContext(
            question="Test?",
            entities=[],
            gold_papers=["PMC1234567"],
            gold_documents={},
            noise_papers=[],
            noise_documents={},
            all_papers=["PMC1234567"],
            noise_strategy="",
            gold_paper_stats={},
            noise_paper_stats={}
        )

        # Facts from only 1 paper
        facts = [
            SupportingFact(
                pmcid="PMC1234567",
                sid=0,
                text="Single document.",
                entities=[],
                has_relation=True
            )
        ]

        result = controller._validate_cross_document(
            sample_question,
            context,
            facts
        )

        assert result["passed"] is False
        assert result["num_pmcids_in_facts"] == 1

    def test_validate_entity_coverage_passed(
        self,
        sample_entities,
        sample_supporting_facts
    ):
        """Test entity coverage validation - passed"""
        controller = QualityController()

        result = controller._validate_entity_coverage(
            sample_entities,
            sample_supporting_facts
        )

        assert result["passed"] is True
        assert result["coverage_rate"] == 1.0
        assert len(result["missing_entities"]) == 0

    def test_validate_entity_coverage_partial(
        self,
        sample_entities
    ):
        """Test entity coverage validation - partial"""
        controller = QualityController()

        # Facts covering only BRCA1
        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="BRCA1 in cancer.",
                entities=["BRCA1"],
                has_relation=True
            )
        ]

        result = controller._validate_entity_coverage(
            sample_entities,
            facts
        )

        assert result["passed"] is False  # Less than 100% coverage
        assert result["coverage_rate"] == 1.0 / 3.0
        assert len(result["missing_entities"]) == 2

    def test_validate_minimization(
        self,
        sample_question,
        sample_supporting_facts
    ):
        """Test minimization validation"""
        controller = QualityController()

        result = controller._validate_minimization(
            sample_question,
            sample_supporting_facts
        )

        assert isinstance(result, MinimizationResult)
        assert hasattr(result, "is_minimized")

    def test_validate_evidence_copy_passed(
        self,
        sample_answer,
        sample_supporting_facts
    ):
        """Test evidence copy validation - passed"""
        controller = QualityController()

        result = controller._validate_evidence_copy(
            sample_answer,
            sample_supporting_facts
        )

        assert result["passed"] is True
        assert result["is_verified"] is True
        assert result["char_match_rate"] == 1.0

    def test_validate_evidence_copy_failed(self):
        """Test evidence copy validation - failed"""
        controller = QualityController()

        # Answer with incorrect evidence
        answer = SyntheticAnswer(
            question="Test?",
            reasoning="<|think|><|EVIDENCE|>Not in facts.</|EVIDENCE|></|think|>",
            final_answer="<|answer|>Test</|answer|>",
            supporting_facts=[]
        )

        facts = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="Different text.",
                entities=[],
                has_relation=True
            )
        ]

        result = controller._validate_evidence_copy(answer, facts)

        assert result["passed"] is False
        assert result["is_verified"] is False

    def test_validate_sample_passed(
        self,
        sample_question,
        sample_entities,
        sample_context,
        sample_supporting_facts,
        sample_answer
    ):
        """Test complete sample validation - passed"""
        controller = QualityController()

        result = controller.validate_sample(
            question=sample_question,
            entities=sample_entities,
            context=sample_context,
            supporting_facts=sample_supporting_facts,
            answer=sample_answer
        )

        assert isinstance(result, ValidationResult)
        assert hasattr(result, "is_valid")
        assert hasattr(result, "metrics")
        assert hasattr(result, "issues")

    def test_validate_sample_metrics(
        self,
        sample_question,
        sample_entities,
        sample_context,
        sample_supporting_facts,
        sample_answer
    ):
        """Test quality metrics calculation"""
        controller = QualityController()

        result = controller.validate_sample(
            question=sample_question,
            entities=sample_entities,
            context=sample_context,
            supporting_facts=sample_supporting_facts,
            answer=sample_answer
        )

        metrics = result.metrics
        assert isinstance(metrics, QualityMetrics)
        assert 0.0 <= metrics.cross_doc_score <= 1.0
        assert 0.0 <= metrics.entity_coverage_score <= 1.0
        assert 0.0 <= metrics.minimization_score <= 1.0
        assert 0.0 <= metrics.evidence_copy_score <= 1.0
        assert 0.0 <= metrics.overall_score <= 1.0

    def test_export_validation_report(
        self,
        tmp_path,
        sample_question,
        sample_entities,
        sample_context,
        sample_supporting_facts,
        sample_answer
    ):
        """Test validation report export"""
        controller = QualityController()

        result = controller.validate_sample(
            question=sample_question,
            entities=sample_entities,
            context=sample_context,
            supporting_facts=sample_supporting_facts,
            answer=sample_answer
        )

        output_path = tmp_path / "validation_report.json"
        controller.export_validation_report(result, str(output_path))

        assert output_path.exists()

        # Load and verify
        import json
        with open(output_path, 'r') as f:
            data = json.load(f)

        assert "is_valid" in data
        assert "status" in data
        assert "metrics" in data
        assert "dimension_results" in data


class TestValidationResult:
    """Test ValidationResult dataclass"""

    def test_result_creation(self):
        """Test creating validation result"""
        result = ValidationResult(
            is_valid=True,
            status=ValidationStatus.PASSED,
            metrics=QualityMetrics(
                cross_doc_score=1.0,
                entity_coverage_score=1.0,
                minimization_score=1.0,
                evidence_copy_score=1.0,
                overall_score=1.0,
                dimensions_passed=[],
                dimensions_failed=[]
            ),
            issues=[],
            critical_issues=[],
            cross_doc_result={},
            entity_coverage_result={},
            minimization_result={},
            evidence_copy_result={}
        )

        assert result.is_valid is True
        assert result.status == ValidationStatus.PASSED
        assert result.num_issues == 0
        assert result.num_critical_issues == 0


class TestQualityMetrics:
    """Test QualityMetrics dataclass"""

    def test_metrics_creation(self):
        """Test creating quality metrics"""
        metrics = QualityMetrics(
            cross_doc_score=1.0,
            entity_coverage_score=0.8,
            minimization_score=0.9,
            evidence_copy_score=0.95,
            overall_score=0.91,
            dimensions_passed=["cross_document", "entity_coverage"],
            dimensions_failed=["minimization"]
        )

        assert metrics.cross_doc_score == 1.0
        assert metrics.overall_score == 0.91
        assert len(metrics.dimensions_passed) == 2
        assert len(metrics.dimensions_failed) == 1


class TestValidationIssue:
    """Test ValidationIssue dataclass"""

    def test_issue_creation(self):
        """Test creating validation issue"""
        issue = ValidationIssue(
            dimension="cross_document",
            severity="error",
            message="Cross-document validation failed",
            details={"num_pmcids": 1}
        )

        assert issue.dimension == "cross_document"
        assert issue.severity == "error"
        assert issue.message == "Cross-document validation failed"
        assert issue.details["num_pmcids"] == 1


class TestValidationStatus:
    """Test ValidationStatus enum"""

    def test_status_values(self):
        """Test status values"""
        assert ValidationStatus.PASSED.value == "passed"
        assert ValidationStatus.FAILED.value == "failed"
        assert ValidationStatus.WARNING.value == "warning"
