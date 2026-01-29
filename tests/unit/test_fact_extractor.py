"""
Unit tests for Supporting Fact Extractor

Tests the core functionality:
1. Candidate sentence extraction
2. LLM-based fact selection
3. Entity coverage selection
4. Minimization validation
5. Entity coverage verification
6. Export functionality
"""

import pytest
import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.agents.fact_extractor import (
    SupportingFactExtractor,
    SupportingFact,
    MinimizationResult
)


@pytest.fixture
def sample_gold_documents():
    """Create sample gold documents for testing"""
    return {
        "PMC1234567": {
            "pmcid": "PMC1234567",
            "sentences": [
                {"sid": 0, "text": "BRCA1 is associated with breast cancer risk."},
                {"sid": 1, "text": "TP53 mutations occur in lung cancer patients."},
                {"sid": 2, "text": "Both BRCA1 and TP53 play roles in DNA repair."}
            ],
            "num_sentences": 3
        },
        "PMC2345678": {
            "pmcid": "PMC2345678",
            "sentences": [
                {"sid": 0, "text": "TP53 is a tumor suppressor gene."},
                {"sid": 1, "text": "BRCA1 mutations increase breast cancer susceptibility."}
            ],
            "num_sentences": 2
        }
    }


@pytest.fixture
def sample_question():
    """Sample question for testing"""
    return "How do BRCA1 and TP53 differ in their roles in breast cancer?"


@pytest.fixture
def sample_entities():
    """Sample entities for testing"""
    return ["BRCA1", "TP53", "breast cancer"]


class TestSupportingFactExtractor:
    """Test Supporting Fact Extractor"""

    def test_initialization(self):
        """Test extractor initialization"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            assert extractor is not None
            assert extractor.model == "glm-4-plus"

    def test_initialization_requires_api_key(self):
        """Test that extractor requires API key"""
        with patch('src.agents.fact_extractor.get_secret', return_value=""):
            with pytest.raises(ValueError, match="API key must be provided"):
                SupportingFactExtractor(api_key=None)

    def test_extract_candidate_sentences(
        self,
        sample_question,
        sample_entities,
        sample_gold_documents
    ):
        """Test candidate sentence extraction"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            candidates = extractor._extract_candidate_sentences(
                sample_question,
                sample_entities,
                sample_gold_documents
            )

            assert len(candidates) > 0
            assert all(isinstance(c, SupportingFact) for c in candidates)

            # Check that candidates have entities
            entities_in_candidates = []
            for c in candidates:
                entities_in_candidates.extend(c.entities)

            # Should have at least some entities
            assert len(entities_in_candidates) > 0

    def test_extract_supporting_facts_entity_coverage(
        self,
        sample_question,
        sample_entities,
        sample_gold_documents
    ):
        """Test fact extraction with entity coverage strategy"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            facts = extractor.extract_supporting_facts(
                question=sample_question,
                entities=sample_entities,
                gold_documents=sample_gold_documents,
                strategy="entity_coverage"
            )

            assert isinstance(facts, list)
            assert all(isinstance(f, SupportingFact) for f in facts)

    def test_extract_supporting_facts_invalid_strategy(
        self,
        sample_question,
        sample_entities,
        sample_gold_documents
    ):
        """Test that invalid strategy raises error"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            with pytest.raises(ValueError, match="Unknown strategy"):
                extractor.extract_supporting_facts(
                    question=sample_question,
                    entities=sample_entities,
                    gold_documents=sample_gold_documents,
                    strategy="invalid_strategy"
                )

    @patch('src.agents.fact_extractor.OpenAI')
    def test_llm_select_facts(
        self,
        mock_openai,
        sample_question,
        sample_gold_documents
    ):
        """Test LLM-based fact selection"""
        # Mock LLM response
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "[0, 2]"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        extractor = SupportingFactExtractor(api_key="test-key")

        # Create sample candidates
        candidates = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="BRCA1 is associated with breast cancer.",
                entities=["BRCA1", "breast cancer"],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC123",
                sid=1,
                text="TP53 is a tumor suppressor.",
                entities=["TP53"],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC123",
                sid=2,
                text="Both genes play roles in DNA repair.",
                entities=["BRCA1", "TP53"],
                has_relation=False
            )
        ]

        selected = extractor._llm_select_facts(sample_question, candidates)

        assert len(selected) == 2
        assert selected[0].sid == 0
        assert selected[1].sid == 2

    @patch('src.agents.fact_extractor.OpenAI')
    def test_llm_select_facts_fallback(
        self,
        mock_openai,
        sample_question
    ):
        """Test LLM selection fallback on error"""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API error")
        mock_openai.return_value = mock_client

        extractor = SupportingFactExtractor(api_key="test-key")

        candidates = [
            SupportingFact(
                pmcid="PMC123",
                sid=0,
                text="Fact 1",
                entities=["BRCA1"],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC123",
                sid=1,
                text="Fact 2",
                entities=["TP53"],
                has_relation=True
            ),
            SupportingFact(
                pmcid="PMC123",
                sid=2,
                text="Fact 3",
                entities=["BRCA1", "TP53"],
                has_relation=True
            )
        ]

        selected = extractor._llm_select_facts(sample_question, candidates)

        # Should return top 3 as fallback
        assert len(selected) <= 3

    def test_entity_coverage_select(
        self,
        sample_question,
        sample_entities,
        sample_gold_documents
    ):
        """Test entity coverage selection strategy"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            # Create sample candidates
            candidates = [
                SupportingFact(
                    pmcid="PMC123",
                    sid=0,
                    text="BRCA1 is associated with breast cancer.",
                    entities=["BRCA1", "breast cancer"],
                    has_relation=True
                ),
                SupportingFact(
                    pmcid="PMC123",
                    sid=1,
                    text="TP53 is a tumor suppressor.",
                    entities=["TP53"],
                    has_relation=True
                ),
                SupportingFact(
                    pmcid="PMC123",
                    sid=2,
                    text="Both genes play roles in DNA repair.",
                    entities=["BRCA1", "TP53"],
                    has_relation=False
                )
            ]

            selected = extractor._entity_coverage_select(
                sample_question,
                sample_entities,
                candidates
            )

            assert len(selected) > 0
            # Should select facts covering entities
            covered_entities = set()
            for fact in selected:
                covered_entities.update(fact.entities)

            # At least some entities should be covered
            assert len(covered_entities) > 0

    def test_validate_minimization(
        self,
        sample_question,
        sample_entities
    ):
        """Test minimization validation"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            # Create minimal set (each fact is necessary)
            facts = [
                SupportingFact(
                    pmcid="PMC123",
                    sid=0,
                    text="BRCA1 is associated with breast cancer.",
                    entities=["BRCA1"],
                    has_relation=True
                ),
                SupportingFact(
                    pmcid="PMC456",
                    sid=0,
                    text="TP53 suppresses tumors in breast cancer.",
                    entities=["TP53", "breast cancer"],
                    has_relation=True
                )
            ]

            result = extractor.validate_minimization(
                sample_question,
                facts,
                use_llm=False
            )

            assert isinstance(result, MinimizationResult)
            assert hasattr(result, "is_minimized")
            assert hasattr(result, "necessary_sentences")
            assert hasattr(result, "validation_details")

    def test_verify_entity_coverage(self, sample_question, sample_entities):
        """Test entity coverage verification"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            # Case 1: All entities covered
            facts_covered = [
                SupportingFact(
                    pmcid="PMC123",
                    sid=0,
                    text="BRCA1 and TP53 in breast cancer.",
                    entities=["BRCA1", "TP53", "breast cancer"],
                    has_relation=True
                )
            ]

            is_covered, missing = extractor.verify_entity_coverage(
                sample_entities,
                facts_covered
            )

            assert is_covered
            assert len(missing) == 0

            # Case 2: Not all entities covered
            facts_partial = [
                SupportingFact(
                    pmcid="PMC123",
                    sid=0,
                    text="BRCA1 in cancer.",
                    entities=["BRCA1"],
                    has_relation=True
                )
            ]

            is_covered, missing = extractor.verify_entity_coverage(
                sample_entities,
                facts_partial
            )

            assert not is_covered
            assert len(missing) > 0
            assert "TP53" in missing

    def test_export_supporting_facts(self, tmp_path, sample_question, sample_entities):
        """Test exporting supporting facts"""
        with patch('src.agents.fact_extractor.OpenAI'):
            extractor = SupportingFactExtractor(api_key="test-key")

            facts = [
                SupportingFact(
                    pmcid="PMC123",
                    sid=0,
                    text="BRCA1 is associated with breast cancer.",
                    entities=["BRCA1", "breast cancer"],
                    has_relation=True
                )
            ]

            output_path = tmp_path / "supporting_facts.json"
            extractor.export_supporting_facts(facts, str(output_path))

            assert output_path.exists()

            # Load and verify
            with open(output_path, 'r') as f:
                data = json.load(f)

            assert data["num_facts"] == 1
            assert len(data["facts"]) == 1
            assert data["facts"][0]["pmcid"] == "PMC123"
            assert data["facts"][0]["sid"] == 0


class TestSupportingFact:
    """Test SupportingFact dataclass"""

    def test_fact_creation(self):
        """Test creating a supporting fact"""
        fact = SupportingFact(
            pmcid="PMC1234567",
            sid=42,
            text="BRCA1 is associated with breast cancer.",
            entities=["BRCA1", "breast cancer"],
            has_relation=True,
            relevance_score=0.95
        )

        assert fact.pmcid == "PMC1234567"
        assert fact.sid == 42
        assert fact.entities == ["BRCA1", "breast cancer"]
        assert fact.has_relation is True
        assert fact.relevance_score == 0.95

    def test_fact_to_dict(self):
        """Test converting fact to dictionary"""
        fact = SupportingFact(
            pmcid="PMC1234567",
            sid=42,
            text="Test sentence.",
            entities=["BRCA1"],
            has_relation=False,
            relevance_score=0.5
        )

        fact_dict = fact.to_dict()

        assert isinstance(fact_dict, dict)
        assert fact_dict["pmcid"] == "PMC1234567"
        assert fact_dict["sid"] == 42
        assert fact_dict["text"] == "Test sentence."
        assert fact_dict["entities"] == ["BRCA1"]
        assert fact_dict["has_relation"] is False
        assert fact_dict["relevance_score"] == 0.5


class TestMinimizationResult:
    """Test MinimizationResult dataclass"""

    def test_result_creation(self):
        """Test creating minimization result"""
        result = MinimizationResult(
            is_minimized=True,
            removed_sentences=[],
            necessary_sentences=[0, 1],
            validation_details=[
                {"index": 0, "fact": "Fact 1", "is_removable": False},
                {"index": 1, "fact": "Fact 2", "is_removable": False}
            ]
        )

        assert result.is_minimized is True
        assert len(result.necessary_sentences) == 2
        assert len(result.removed_sentences) == 0
        assert len(result.validation_details) == 2
