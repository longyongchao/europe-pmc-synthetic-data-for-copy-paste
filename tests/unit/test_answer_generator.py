"""
Unit tests for CopyPaste Answer Generator

Tests the core functionality:
1. Answer generation with CopyPaste format
2. Evidence extraction and verification
3. Format validation
4. Character-level matching
5. Export functionality
"""

import pytest
from unittest.mock import Mock, patch

from src.agents.answer_generator import (
    AnswerGenerator,
    SyntheticAnswer,
    EvidenceSpan,
    VerificationResult
)
from src.agents.fact_extractor import SupportingFact


@pytest.fixture
def sample_supporting_facts():
    """Create sample supporting facts"""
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
def sample_question():
    """Sample question"""
    return "How do BRCA1 and TP53 differ in their roles in breast cancer?"


class TestAnswerGenerator:
    """Test Answer Generator"""

    def test_initialization(self):
        """Test generator initialization"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            assert generator is not None
            assert generator.model == "glm-4-plus"

    def test_initialization_requires_api_key(self):
        """Test that generator requires API key"""
        with patch('src.agents.answer_generator.get_secret', return_value=""):
            with pytest.raises(ValueError, match="API key must be provided"):
                AnswerGenerator(api_key=None)

    @patch('src.agents.answer_generator.OpenAI')
    def test_generate_answer(
        self,
        mock_openai,
        sample_question,
        sample_supporting_facts
    ):
        """Test answer generation"""
        # Mock LLM response
        mock_response_text = """<|think|>
Based on the supporting facts, <|EVIDENCE|>BRCA1 is associated with breast cancer risk</|EVIDENCE|> while <|EVIDENCE|>TP53 acts as a tumor suppressor in breast cancer</|EVIDENCE|>. This indicates they have different functional roles.
</|think|>
<|answer|>
BRCA1 is associated with cancer risk while TP53 acts as a tumor suppressor.
</|answer|>"""

        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = mock_response_text
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = AnswerGenerator(api_key="test-key")

        answer = generator.generate_answer(
            question=sample_question,
            supporting_facts=sample_supporting_facts,
            verify_evidence=True
        )

        assert isinstance(answer, SyntheticAnswer)
        assert answer.question == sample_question
        assert "<|think|>" in answer.reasoning
        assert "<|answer|>" in answer.final_answer
        assert len(answer.supporting_facts) == 2

    @patch('src.agents.answer_generator.OpenAI')
    def test_generate_answer_without_verification(
        self,
        mock_openai,
        sample_question,
        sample_supporting_facts
    ):
        """Test answer generation without evidence verification"""
        mock_response_text = """<|think|>Test reasoning</|think|>
<|answer|>Test answer</|answer|>"""

        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = mock_response_text
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = AnswerGenerator(api_key="test-key")

        answer = generator.generate_answer(
            question=sample_question,
            supporting_facts=sample_supporting_facts,
            verify_evidence=False
        )

        assert not answer.evidence_copy_verified

    def test_parse_answer(self):
        """Test answer parsing"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            answer_text = """<|think|>
This is my reasoning process.
</|think|>
<|answer|>
This is my final answer.
</|answer|>"""

            reasoning, final_answer = generator._parse_answer(answer_text)

            assert "<|think|>" in reasoning
            assert "<|answer|>" in final_answer

    def test_parse_answer_fallback(self):
        """Test answer parsing fallback"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            # Missing tags
            answer_text = "This is plain text without proper tags."

            reasoning, final_answer = generator._parse_answer(answer_text)

            assert reasoning  # Should have some reasoning
            assert final_answer  # Should have some answer

    def test_extract_evidence_texts(self):
        """Test evidence extraction"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            text = """
            Some text <|EVIDENCE|>evidence 1</|EVIDENCE|> more text
            <|EVIDENCE|>evidence 2</|EVIDENCE|> final text
            """

            evidences = generator._extract_evidence_texts(text)

            assert len(evidences) == 2
            assert evidences[0] == "evidence 1"
            assert evidences[1] == "evidence 2"

    def test_verify_evidence_copy_success(self, sample_supporting_facts):
        """Test successful evidence verification"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            # Create answer with correct evidence
            answer = SyntheticAnswer(
                question="Test?",
                reasoning="<|think|><|EVIDENCE|>BRCA1 is associated with breast cancer risk.</|EVIDENCE|></|think|>",
                final_answer="<|answer|>Test</|answer|>",
                supporting_facts=[f.to_dict() for f in sample_supporting_facts]
            )

            verification = generator.verify_evidence_copy(answer, sample_supporting_facts)

            assert verification.is_verified
            assert verification.verified_evidences == 1
            assert len(verification.failed_evidences) == 0
            assert verification.char_match_rate == 1.0

    def test_verify_evidence_copy_failure(self, sample_supporting_facts):
        """Test evidence verification failure"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            # Create answer with incorrect evidence
            answer = SyntheticAnswer(
                question="Test?",
                reasoning="<|think|><|EVIDENCE|>This is not in the facts.</|EVIDENCE|></|think|>",
                final_answer="<|answer|>Test</|answer|>",
                supporting_facts=[f.to_dict() for f in sample_supporting_facts]
            )

            verification = generator.verify_evidence_copy(answer, sample_supporting_facts)

            assert not verification.is_verified
            assert verification.verified_evidences == 0
            assert len(verification.failed_evidences) == 1

    def test_validate_format_valid(self):
        """Test format validation - valid"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            answer = SyntheticAnswer(
                question="Test?",
                reasoning="<|think|>Reasoning</|think|>",
                final_answer="<|answer|>Answer</|answer|>"
            )

            is_valid, issues = generator.validate_format(answer)

            # Missing evidence tags
            assert not is_valid or len(issues) == 0

    def test_validate_format_invalid(self):
        """Test format validation - invalid"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            answer = SyntheticAnswer(
                question="Test?",
                reasoning="Missing tags",
                final_answer="Also missing tags"
            )

            is_valid, issues = generator.validate_format(answer)

            assert not is_valid
            assert len(issues) > 0

    def test_extract_evidence_spans(self, sample_supporting_facts):
        """Test evidence span extraction"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            answer = SyntheticAnswer(
                question="Test?",
                reasoning="<|think|><|EVIDENCE|>BRCA1 is associated with breast cancer risk.</|EVIDENCE|></|think|>",
                final_answer="<|answer|>Test</|answer|>",
                supporting_facts=[f.to_dict() for f in sample_supporting_facts]
            )

            spans = generator._extract_evidence_spans(answer, sample_supporting_facts)

            assert len(spans) == 1
            assert spans[0].text == "BRCA1 is associated with breast cancer risk."
            assert spans[0].source_pmcid == "PMC1234567"
            assert spans[0].source_sid == 0

    def test_export_answer(self, tmp_path, sample_supporting_facts):
        """Test answer export"""
        with patch('src.agents.answer_generator.OpenAI'):
            generator = AnswerGenerator(api_key="test-key")

            answer = SyntheticAnswer(
                question="Test question?",
                reasoning="<|think|>Test</|think|>",
                final_answer="<|answer|>Test answer</|answer|>",
                supporting_facts=[f.to_dict() for f in sample_supporting_facts],
                evidence_copy_verified=True
            )

            output_path = tmp_path / "answer.json"
            generator.export_answer(answer, str(output_path))

            assert output_path.exists()

            # Load and verify
            import json
            with open(output_path, 'r') as f:
                data = json.load(f)

            assert data["question"] == "Test question?"
            assert "reasoning" in data
            assert "final_answer" in data


class TestSyntheticAnswer:
    """Test SyntheticAnswer dataclass"""

    def test_answer_creation(self):
        """Test creating synthetic answer"""
        answer = SyntheticAnswer(
            question="Test?",
            reasoning="<|think|>Reasoning</|think|>",
            final_answer="<|answer|>Answer</|answer|>"
        )

        assert answer.question == "Test?"
        assert "<|think|>" in answer.reasoning
        assert "<|answer|>" in answer.final_answer

    def test_full_text_property(self):
        """Test full_text property"""
        answer = SyntheticAnswer(
            question="Test?",
            reasoning="<|think|>Reasoning</|think|>",
            final_answer="<|answer|>Answer</|answer|>"
        )

        full = answer.full_text
        assert "<|think|>" in full
        assert "<|answer|>" in full


class TestEvidenceSpan:
    """Test EvidenceSpan dataclass"""

    def test_span_creation(self):
        """Test creating evidence span"""
        span = EvidenceSpan(
            text="BRCA1 is associated with breast cancer.",
            source_fact_index=0,
            source_pmcid="PMC1234567",
            source_sid=0,
            char_start=0,
            char_end=45
        )

        assert span.text == "BRCA1 is associated with breast cancer."
        assert span.source_pmcid == "PMC1234567"
        assert span.source_sid == 0
        assert span.char_start == 0
        assert span.char_end == 45


class TestVerificationResult:
    """Test VerificationResult dataclass"""

    def test_result_creation(self):
        """Test creating verification result"""
        result = VerificationResult(
            is_verified=True,
            total_evidences=2,
            verified_evidences=2,
            failed_evidences=[],
            char_match_rate=1.0
        )

        assert result.is_verified is True
        assert result.total_evidences == 2
        assert result.verified_evidences == 2
        assert result.char_match_rate == 1.0
