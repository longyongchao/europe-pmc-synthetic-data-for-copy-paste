"""
Entity-Driven Question Generator

Generates cross-document reasoning questions using LLM based on entity triangles
sampled from the knowledge graph. Questions require multi-hop reasoning across
at least 2 documents.

Usage:
    from src.agents.question_generator import QuestionGenerator
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph first
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Generate questions
    generator = QuestionGenerator(
        kg_builder=kg_builder,
        api_key="your-api-key"
    )

    question = generator.generate_question()

    # Batch generate
    questions = generator.generate_batch(num_questions=10)
"""

import random
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

from openai import OpenAI

from src.agents.kg_builder import (
    KnowledgeGraphBuilder,
    EntityTriangle
)
from config.secrets import get_secret


class QuestionType(Enum):
    """Question types for cross-document reasoning"""
    COMPARATIVE = "comparative"  # Compare entities across documents
    MECHANISTIC = "mechanistic"  # Infer mechanisms
    VALIDATION = "validation"  # Validate relationships


@dataclass
class GeneratedQuestion:
    """Generated question with metadata"""
    id: str
    question: str
    question_type: str
    entity_triangle: Dict[str, Any]
    documents: List[str]
    num_documents: int
    entities: List[str]
    prompt: str
    raw_response: str


@dataclass
class QuestionGenerationStats:
    """Statistics for question generation"""
    total_attempted: int = 0
    total_success: int = 0
    total_failed: int = 0
    by_type: Dict[str, int] = field(default_factory=dict)
    avg_documents: float = 0.0
    failure_reasons: Dict[str, int] = field(default_factory=dict)


class QuestionGenerator:
    """
    Generate cross-document reasoning questions using LLM

    Features:
    - Sample entity chains from cross-document triangles
    - Generate diverse question types (comparative, mechanistic, validation)
    - Use GLM-4.7 API with structured prompts
    - Ensure cross-document requirement (≥2 papers)
    - Validate entity coverage
    """

    def __init__(
        self,
        kg_builder: KnowledgeGraphBuilder,
        api_key: Optional[str] = None,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4/",
        model: str = "glm-4-plus",
        temperature: float = 0.8
    ):
        """
        Initialize question generator

        Args:
            kg_builder: KnowledgeGraphBuilder instance (must be built)
            api_key: LLM API key (uses config if None)
            base_url: API base URL
            model: Model name
            temperature: Sampling temperature
        """
        # Validate knowledge graph is built
        if not kg_builder.entity_index or not kg_builder.cross_doc_chains:
            raise ValueError("Knowledge graph must be built before initializing QuestionGenerator")

        self.kg_builder = kg_builder

        # Initialize LLM client
        api_key = api_key or get_secret("zhipu_api_key")
        if not api_key:
            raise ValueError("API key must be provided or configured in secrets.yaml")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature

        # Statistics
        self.stats = QuestionGenerationStats()

        # Question counter
        self._question_counter = 0

    def generate_question(
        self,
        question_type: Optional[QuestionType] = None,
        min_documents: int = 2,
        max_documents: Optional[int] = None,
        entity_triangle: Optional[EntityTriangle] = None
    ) -> GeneratedQuestion:
        """
        Generate a single cross-document reasoning question

        Args:
            question_type: Type of question to generate (random if None)
            min_documents: Minimum number of documents in triangle
            max_documents: Maximum number of documents (None for no limit)
            entity_triangle: Specific triangle to use (random if None)

        Returns:
            GeneratedQuestion object

        Raises:
            ValueError: If no suitable triangles found
            RuntimeError: If LLM generation fails
        """
        # Sample entity triangle
        if entity_triangle is None:
            triangle = self._sample_triangle(min_documents, max_documents)
        else:
            triangle = entity_triangle

        if not triangle:
            raise ValueError(f"No suitable triangles found with min_documents={min_documents}")

        # Determine question type
        if question_type is None:
            question_type = random.choice(list(QuestionType))

        # Build prompt
        prompt = self._build_prompt(triangle, question_type)

        # Call LLM
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature
            )

            question_text = response.choices[0].message.content.strip()

            # Create question object
            self._question_counter += 1

            question = GeneratedQuestion(
                id=f"q_{self._question_counter:05d}",
                question=question_text,
                question_type=question_type.value,
                entity_triangle={
                    "gene1": triangle.gene1,
                    "disease": triangle.disease,
                    "gene2": triangle.gene2,
                    "documents": list(triangle.documents),
                    "docs_by_entity": {
                        k: list(v) for k, v in triangle.docs_by_entity.items()
                    }
                },
                documents=list(triangle.documents),
                num_documents=triangle.num_documents,
                entities=[triangle.gene1, triangle.disease, triangle.gene2],
                prompt=prompt,
                raw_response=question_text
            )

            # Update statistics
            self.stats.total_attempted += 1
            self.stats.total_success += 1
            self.stats.by_type[question_type.value] = self.stats.by_type.get(question_type.value, 0) + 1

            return question

        except Exception as e:
            self.stats.total_attempted += 1
            self.stats.total_failed += 1
            self.stats.failure_reasons[str(type(e).__name__)] = \
                self.stats.failure_reasons.get(str(type(e).__name__), 0) + 1

            raise RuntimeError(f"LLM generation failed: {e}")

    def generate_batch(
        self,
        num_questions: int = 10,
        min_documents: int = 2,
        max_documents: Optional[int] = None,
        diversity_types: bool = True
    ) -> List[GeneratedQuestion]:
        """
        Generate multiple questions with diversity

        Args:
            num_questions: Number of questions to generate
            min_documents: Minimum number of documents in triangles
            max_documents: Maximum number of documents
            diversity_types: Whether to balance question types

        Returns:
            List of GeneratedQuestion objects
        """
        questions = []

        # Calculate questions per type for diversity
        if diversity_types:
            questions_per_type = num_questions // len(QuestionType)
            remainder = num_questions % len(QuestionType)
        else:
            questions_per_type = num_questions
            remainder = 0

        # Generate questions
        for qtype in QuestionType:
            count = questions_per_type
            if diversity_types and qtype == list(QuestionType)[-1]:
                count += remainder  # Add remainder to last type

            for _ in range(count):
                try:
                    question = self.generate_question(
                        question_type=qtype,
                        min_documents=min_documents,
                        max_documents=max_documents
                    )
                    questions.append(question)
                except Exception as e:
                    print(f"⚠️  Failed to generate question: {e}")
                    continue

        # Update average documents
        if questions:
            self.stats.avg_documents = sum(q.num_documents for q in questions) / len(questions)

        return questions

    def _sample_triangle(
        self,
        min_documents: int = 2,
        max_documents: Optional[int] = None
    ) -> Optional[EntityTriangle]:
        """
        Sample a random entity triangle matching criteria

        Args:
            min_documents: Minimum number of documents
            max_documents: Maximum number of documents

        Returns:
            EntityTriangle or None
        """
        triangles = self.kg_builder.get_cross_doc_triangles(
            min_docs=min_documents,
            max_docs=max_documents
        )

        if not triangles:
            return None

        return random.choice(triangles)

    def _build_prompt(
        self,
        triangle: EntityTriangle,
        question_type: QuestionType
    ) -> str:
        """
        Build LLM prompt for question generation

        Args:
            triangle: Entity triangle
            question_type: Type of question to generate

        Returns:
            Prompt string
        """
        # Format entity information
        entity_info = f"""
Entity Triangle:
- Gene1: {triangle.gene1}
  - Type: Gene/Protein
  - Appears in documents: {list(triangle.docs_by_entity[triangle.gene1])}

- Disease: {triangle.disease}
  - Type: Disease
  - Appears in documents: {list(triangle.docs_by_entity[triangle.disease])}

- Gene2: {triangle.gene2}
  - Type: Gene/Protein
  - Appears in documents: {list(triangle.docs_by_entity[triangle.gene2])}

Cross-Document Distribution:
- Total unique documents: {triangle.num_documents}
- Documents: {list(triangle.documents)}
"""

        # Question type-specific instructions
        type_instructions = {
            QuestionType.COMPARATIVE: """
Question Type: Comparative

Generate a question that asks to COMPARE the two genes (Gene1 and Gene2) in the context of the disease.
Focus on differences in:
- Expression levels
- Functional roles
- Mechanisms of action
- Clinical significance

Example template:
"How do {gene1} and {gene2} differ in their role in {disease}?"
""",

            QuestionType.MECHANISTIC: """
Question Type: Mechanistic

Generate a question that asks to INFER the underlying mechanism involving both genes in the disease.
Focus on:
- Pathway interactions
- Regulatory relationships
- Synergistic or antagonistic effects
- Molecular mechanisms

Example template:
"Based on the relationship between {gene1} and {gene2} in {disease}, what is the proposed mechanism of interaction?"
""",

            QuestionType.VALIDATION: """
Question Type: Validation

Generate a question that asks to VALIDATE or VERIFY a relationship involving both genes and the disease.
Focus on:
- Confirming associations
- Contradictory evidence
- Context-dependent validity
- Experimental validation

Example template:
"Does {gene1} play the same role in {disease} as {gene2}? Compare and contrast their involvement."
"""
        }

        instruction = type_instructions[question_type]

        # Build full prompt
        prompt = f"""You are a biomedical literature analysis expert. Your task is to generate a cross-document reasoning question based on the provided entity triangle.

{entity_info}

{instruction}

Requirements:
1. The question MUST require information from at least 2 different documents to answer
2. The question should involve multi-hop reasoning (not simple fact retrieval)
3. The question should involve relationships between the entities
4. Use clear, scientific language
5. Make the question specific and answerable

Generate the question (output ONLY the question, no explanation):"""

        # Substitute entity names in template examples
        prompt = prompt.replace("{gene1}", triangle.gene1)
        prompt = prompt.replace("{gene2}", triangle.gene2)
        prompt = prompt.replace("{disease}", triangle.disease)

        return prompt

    def export_questions(
        self,
        questions: List[GeneratedQuestion],
        output_path: str
    ) -> None:
        """
        Export generated questions to JSON

        Args:
            questions: List of GeneratedQuestion objects
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        questions_data = []
        for q in questions:
            question_dict = {
                "id": q.id,
                "question": q.question,
                "question_type": q.question_type,
                "entity_triangle": q.entity_triangle,
                "documents": q.documents,
                "num_documents": q.num_documents,
                "entities": q.entities
            }
            questions_data.append(question_dict)

        # Add statistics
        output_data = {
            "num_questions": len(questions_data),
            "statistics": {
                "total_attempted": self.stats.total_attempted,
                "total_success": self.stats.total_success,
                "total_failed": self.stats.total_failed,
                "by_type": self.stats.by_type,
                "avg_documents": self.stats.avg_documents,
                "failure_reasons": self.stats.failure_reasons
            },
            "questions": questions_data
        }

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"✓ {len(questions)} questions exported to {output_path}")

    def validate_question(self, question: GeneratedQuestion) -> Tuple[bool, List[str]]:
        """
        Validate a generated question

        Checks:
        1. Cross-document requirement (≥2 documents)
        2. Entity coverage (all entities mentioned)
        3. Question type matches expected type
        4. Question is well-formed

        Args:
            question: GeneratedQuestion to validate

        Returns:
            (is_valid, list of issues)
        """
        issues = []

        # Check 1: Cross-document
        if question.num_documents < 2:
            issues.append(f"Question only involves {question.num_documents} document(s), requires ≥2")

        # Check 2: Entity coverage
        for entity in question.entities:
            if entity.lower() not in question.question.lower():
                issues.append(f"Entity '{entity}' not mentioned in question")

        # Check 3: Question well-formed
        if len(question.question) < 20:
            issues.append("Question too short")

        if not question.question.strip().endswith('?'):
            issues.append("Question doesn't end with '?'")

        return len(issues) == 0, issues


if __name__ == "__main__":
    # Test the question generator
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph
    print("🔧 Building knowledge graph...")
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Initialize generator
    print("📝 Initializing question generator...")
    generator = QuestionGenerator(kg_builder=kg_builder)

    # Generate sample questions
    print("\n🎯 Generating sample questions...\n")

    for qtype in QuestionType:
        try:
            question = generator.generate_question(question_type=qtype)
            print(f"✓ {qtype.value.upper()}: {question.question}")
            print(f"  Documents: {question.num_documents}")
            print(f"  Entities: {question.entities}")
            print()

        except Exception as e:
            print(f"✗ {qtype.value.upper()}: Failed - {e}\n")

    # Generate batch
    print("📦 Generating batch of 10 questions...")
    questions = generator.generate_batch(num_questions=10, diversity_types=True)

    # Validate
    valid_count = 0
    for q in questions:
        is_valid, issues = generator.validate_question(q)
        if is_valid:
            valid_count += 1
        else:
            print(f"⚠️  Question {q.id} has issues: {issues}")

    print(f"\n✓ {valid_count}/{len(questions)} questions passed validation")

    # Export
    generator.export_questions(questions, "data/interim/questions_sampled.json")
