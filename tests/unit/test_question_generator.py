"""
Unit tests for Question Generator

Tests the core functionality:
1. Question generation with different types
2. Entity triangle sampling
3. Prompt building
4. Batch generation
5. Question validation
6. Export functionality
"""

import pytest
import json
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from src.agents.question_generator import (
    QuestionGenerator,
    QuestionType,
    GeneratedQuestion,
    QuestionGenerationStats
)
from src.agents.kg_builder import (
    KnowledgeGraphBuilder,
    EntityTriangle
)


@pytest.fixture
def built_kg_builder(sample_annotations):
    """Create a built KG builder for testing"""
    kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
    kg_builder.build()
    return kg_builder


@pytest.fixture
def sample_annotations(tmp_path):
    """Create sample annotations for testing"""
    annotations = {
        "PMC1234567": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "BRCA1 is associated with breast cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 5, "BRCA1", "GP"],
                        [24, 37, "breast cancer", "DS"]
                    ],
                    "rel": "YGD"
                },
                {
                    "sid": 1,
                    "sent": "TP53 mutations occur in lung cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "TP53", "GP"],
                        [23, 33, "lung cancer", "DS"]
                    ],
                    "rel": "YGD"
                }
            ]
        },
        "PMC2345678": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "TP53 is associated with breast cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "TP53", "GP"],
                        [24, 37, "breast cancer", "DS"]
                    ],
                    "rel": "YGD"
                },
                {
                    "sid": 1,
                    "sent": "BRCA1 mutations in breast cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 5, "BRCA1", "GP"],
                        [19, 32, "breast cancer", "DS"]
                    ],
                    "rel": "YGD"
                }
            ]
        },
        "PMC3456789": {
            "annotations": [
                {
                    "sid": 0,
                    "sent": "EGFR is overexpressed in lung cancer.",
                    "section": "ABS",
                    "ner": [
                        [0, 4, "EGFR", "GP"],
                        [23, 33, "lung cancer", "DS"]
                    ],
                    "rel": "YGD"
                }
            ]
        }
    }

    # Write to temporary file
    annotations_path = tmp_path / "test_annotations.json"
    with open(annotations_path, 'w') as f:
        json.dump(annotations, f)

    return annotations_path


@pytest.fixture
def mock_llm_response():
    """Mock LLM response"""
    return "How do BRCA1 and TP53 differ in their roles in breast cancer progression?"


class TestQuestionGenerator:
    """Test Question Generator"""

    def test_initialization(self, built_kg_builder):
        """Test generator initialization"""
        with patch('src.agents.question_generator.OpenAI'):
            generator = QuestionGenerator(
                kg_builder=built_kg_builder,
                api_key="test-key"
            )

            assert generator is not None
            assert generator.kg_builder == built_kg_builder
            assert generator.stats.total_attempted == 0

    def test_initialization_requires_built_kg(self, sample_annotations):
        """Test that generator requires built knowledge graph"""
        kg_builder = KnowledgeGraphBuilder(str(sample_annotations))
        # Don't build it

        with patch('src.agents.question_generator.OpenAI'):
            with pytest.raises(ValueError, match="Knowledge graph must be built"):
                QuestionGenerator(
                    kg_builder=kg_builder,
                    api_key="test-key"
                )

    def test_initialization_requires_api_key(self, built_kg_builder):
        """Test that generator requires API key"""
        with patch('src.agents.question_generator.get_secret', return_value=""):
            with pytest.raises(ValueError, match="API key must be provided"):
                QuestionGenerator(
                    kg_builder=built_kg_builder,
                    api_key=None
                )

    @patch('src.agents.question_generator.OpenAI')
    def test_generate_question_comparative(self, mock_openai, built_kg_builder, mock_llm_response):
        """Test generating comparative question"""
        # Mock LLM response
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = mock_llm_response
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        question = generator.generate_question(question_type=QuestionType.COMPARATIVE)

        assert isinstance(question, GeneratedQuestion)
        assert question.question_type == "comparative"
        assert question.num_documents >= 2
        assert len(question.entities) == 3
        assert generator.stats.total_success == 1

    @patch('src.agents.question_generator.OpenAI')
    def test_generate_question_mechanistic(self, mock_openai, built_kg_builder):
        """Test generating mechanistic question"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "What is the mechanism of interaction between BRCA1 and TP53 in breast cancer?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        question = generator.generate_question(question_type=QuestionType.MECHANISTIC)

        assert question.question_type == "mechanistic"

    @patch('src.agents.question_generator.OpenAI')
    def test_generate_question_validation(self, mock_openai, built_kg_builder):
        """Test generating validation question"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Does BRCA1 play the same role in breast cancer as TP53?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        question = generator.generate_question(question_type=QuestionType.VALIDATION)

        assert question.question_type == "validation"

    @patch('src.agents.question_generator.OpenAI')
    def test_generate_question_random_type(self, mock_openai, built_kg_builder):
        """Test generating question with random type"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test question?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        # Generate without specifying type
        question = generator.generate_question()

        assert question.question_type in ["comparative", "mechanistic", "validation"]

    @patch('src.agents.question_generator.OpenAI')
    def test_generate_question_failure_updates_stats(self, mock_openai, built_kg_builder):
        """Test that generation failures update statistics"""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API error")
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        with pytest.raises(RuntimeError, match="LLM generation failed"):
            generator.generate_question()

        assert generator.stats.total_failed == 1
        assert generator.stats.total_attempted == 1
        assert "Exception" in generator.stats.failure_reasons

    @patch('src.agents.question_generator.OpenAI')
    def test_generate_batch(self, mock_openai, built_kg_builder):
        """Test batch question generation"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test question?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        questions = generator.generate_batch(num_questions=6, diversity_types=True)

        assert len(questions) == 6
        assert generator.stats.total_success == 6

        # Check type distribution (should be roughly balanced)
        type_counts = {}
        for q in questions:
            type_counts[q.question_type] = type_counts.get(q.question_type, 0) + 1

        # Each type should have at least 1 question
        assert len(type_counts) == 3

    def test_sample_triangle(self, built_kg_builder):
        """Test triangle sampling"""
        with patch('src.agents.question_generator.OpenAI'):
            generator = QuestionGenerator(
                kg_builder=built_kg_builder,
                api_key="test-key"
            )

            triangle = generator._sample_triangle(min_documents=2)

            assert triangle is not None
            assert isinstance(triangle, EntityTriangle)
            assert triangle.num_documents >= 2

    def test_sample_triangle_no_match(self, built_kg_builder):
        """Test triangle sampling with no matches"""
        with patch('src.agents.question_generator.OpenAI'):
            generator = QuestionGenerator(
                kg_builder=built_kg_builder,
                api_key="test-key"
            )

            # Request impossible criteria
            triangle = generator._sample_triangle(min_documents=100)

            assert triangle is None

    def test_build_prompt_comparative(self, built_kg_builder):
        """Test prompt building for comparative questions"""
        with patch('src.agents.question_generator.OpenAI'):
            generator = QuestionGenerator(
                kg_builder=built_kg_builder,
                api_key="test-key"
            )

            triangle = generator._sample_triangle(min_documents=2)
            prompt = generator._build_prompt(triangle, QuestionType.COMPARATIVE)

            assert "Gene1:" in prompt
            assert "Disease:" in prompt
            assert "Gene2:" in prompt
            assert triangle.gene1 in prompt
            assert triangle.disease in prompt
            assert triangle.gene2 in prompt
            assert "Comparative" in prompt  # Title case
            assert "COMPARE" in prompt

    def test_build_prompt_mechanistic(self, built_kg_builder):
        """Test prompt building for mechanistic questions"""
        with patch('src.agents.question_generator.OpenAI'):
            generator = QuestionGenerator(
                kg_builder=built_kg_builder,
                api_key="test-key"
            )

            triangle = generator._sample_triangle(min_documents=2)
            prompt = generator._build_prompt(triangle, QuestionType.MECHANISTIC)

            assert "Mechanistic" in prompt  # Title case
            assert "INFER" in prompt

    def test_build_prompt_validation(self, built_kg_builder):
        """Test prompt building for validation questions"""
        with patch('src.agents.question_generator.OpenAI'):
            generator = QuestionGenerator(
                kg_builder=built_kg_builder,
                api_key="test-key"
            )

            triangle = generator._sample_triangle(min_documents=2)
            prompt = generator._build_prompt(triangle, QuestionType.VALIDATION)

            assert "Validation" in prompt  # Title case
            assert "VALIDATE" in prompt

    @patch('src.agents.question_generator.OpenAI')
    def test_validate_question_valid(self, mock_openai, built_kg_builder):
        """Test validation of valid question"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]

        # Create a triangle with specific entities
        triangle = EntityTriangle(
            gene1="BRCA1",
            disease="breast cancer",
            gene2="TP53",
            documents={"PMC1234567", "PMC2345678"},
            docs_by_entity={
                "BRCA1": {"PMC1234567", "PMC2345678"},
                "breast cancer": {"PMC1234567", "PMC2345678"},
                "TP53": {"PMC1234567", "PMC2345678"}
            }
        )

        # Mock response contains all entities
        mock_response.choices[0].message.content = "How do BRCA1 and TP53 differ in breast cancer?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        question = generator.generate_question(entity_triangle=triangle)
        is_valid, issues = generator.validate_question(question)

        assert is_valid
        assert len(issues) == 0

    @patch('src.agents.question_generator.OpenAI')
    def test_validate_question_too_few_docs(self, mock_openai, built_kg_builder):
        """Test validation detects too few documents"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        question = generator.generate_question()

        # Manually set to invalid
        question.num_documents = 1

        is_valid, issues = generator.validate_question(question)

        assert not is_valid
        assert any("requires" in issue for issue in issues)

    @patch('src.agents.question_generator.OpenAI')
    def test_validate_question_missing_entity(self, mock_openai, built_kg_builder):
        """Test validation detects missing entity"""
        mock_client = Mock()
        mock_response = Mock()
        # Generate question without one of the entities
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "What is breast cancer?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        question = generator.generate_question()

        is_valid, issues = generator.validate_question(question)

        assert not is_valid
        assert any("not mentioned" in issue for issue in issues)

    @patch('src.agents.question_generator.OpenAI')
    def test_export_questions(self, mock_openai, built_kg_builder, tmp_path):
        """Test exporting questions to JSON"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test question?"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        generator = QuestionGenerator(
            kg_builder=built_kg_builder,
            api_key="test-key"
        )

        questions = generator.generate_batch(num_questions=3)

        output_path = tmp_path / "questions.json"
        generator.export_questions(questions, str(output_path))

        assert output_path.exists()

        # Load and verify
        with open(output_path, 'r') as f:
            data = json.load(f)

        assert data["num_questions"] == 3
        assert "questions" in data
        assert "statistics" in data
        assert len(data["questions"]) == 3
        assert data["questions"][0]["id"]
        assert data["questions"][0]["question"]
        assert data["questions"][0]["question_type"]


class TestQuestionType:
    """Test QuestionType enum"""

    def test_question_types(self):
        """Test question type values"""
        assert QuestionType.COMPARATIVE.value == "comparative"
        assert QuestionType.MECHANISTIC.value == "mechanistic"
        assert QuestionType.VALIDATION.value == "validation"


class TestGeneratedQuestion:
    """Test GeneratedQuestion dataclass"""

    def test_question_creation(self):
        """Test creating a question"""
        question = GeneratedQuestion(
            id="q_00001",
            question="Test question?",
            question_type="comparative",
            entity_triangle={"gene1": "BRCA1", "disease": "cancer", "gene2": "TP53"},
            documents=["PMC123", "PMC456"],
            num_documents=2,
            entities=["BRCA1", "cancer", "TP53"],
            prompt="Test prompt",
            raw_response="Test question?"
        )

        assert question.id == "q_00001"
        assert question.num_documents == 2
        assert len(question.entities) == 3


class TestQuestionGenerationStats:
    """Test QuestionGenerationStats dataclass"""

    def test_stats_initialization(self):
        """Test stats initialization"""
        stats = QuestionGenerationStats()

        assert stats.total_attempted == 0
        assert stats.total_success == 0
        assert stats.total_failed == 0
        assert stats.by_type == {}
        assert stats.avg_documents == 0.0
        assert stats.failure_reasons == {}
