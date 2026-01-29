"""
Supporting Fact Extractor

Extracts the minimal set of sentences (supporting facts) from gold papers
that are necessary to answer a question. Uses entity annotations to quickly
locate relevant sentences and LLM to select minimal set.

Usage:
    from src.agents.fact_extractor import SupportingFactExtractor
    from src.agents.doc_retriever import DocumentRetriever

    retriever = DocumentRetriever(kg_builder=kg_builder)
    context = retriever.retrieve_context(question, entities)

    extractor = SupportingFactExtractor()
    supporting_facts = extractor.extract_supporting_facts(
        question=context.question,
        entities=context.entities,
        gold_documents=context.gold_documents
    )
"""

import re
from typing import Dict, List, Set, Optional, Any, Tuple
from dataclasses import dataclass
from collections import defaultdict

from openai import OpenAI
from src.data.xml_parser import SentencisedXMLParser
from src.data.annotation_loader import AnnotationLoader
from config.secrets import get_secret


@dataclass
class SupportingFact:
    """A supporting fact (sentence)"""
    pmcid: str
    sid: int
    text: str
    entities: List[str]
    has_relation: bool
    relevance_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "pmcid": self.pmcid,
            "sid": self.sid,
            "text": self.text,
            "entities": self.entities,
            "has_relation": self.has_relation,
            "relevance_score": self.relevance_score
        }


@dataclass
class MinimizationResult:
    """Result of minimization validation"""
    is_minimized: bool
    removed_sentences: List[int]  # Indices of sentences that can be removed
    necessary_sentences: List[int]  # Indices of necessary sentences
    validation_details: List[Dict[str, Any]]


class SupportingFactExtractor:
    """
    Extract supporting facts from documents

    Features:
    - Locate sentences by entity using sid annotations
    - Extract relation sentences (YGD/NGD)
    - Use LLM to select minimal sentence set
    - Validate minimization (removal test)
    - Entity coverage verification
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4/",
        model: str = "glm-4-plus",
        temperature: float = 0.3
    ):
        """
        Initialize supporting fact extractor

        Args:
            api_key: LLM API key (uses config if None)
            base_url: API base URL
            model: Model name
            temperature: Sampling temperature (lower for more deterministic selection)
        """
        # Initialize LLM client
        api_key = api_key or get_secret("zhipu_api_key")
        if not api_key:
            raise ValueError("API key must be provided or configured in secrets.yaml")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature

    def extract_supporting_facts(
        self,
        question: str,
        entities: List[str],
        gold_documents: Dict[str, Any],
        strategy: str = "llm_ranked"
    ) -> List[SupportingFact]:
        """
        Extract supporting facts from gold documents

        Args:
            question: Question text
            entities: List of entities in the question
            gold_documents: Dictionary of PMCID -> document content
            strategy: Extraction strategy ("llm_ranked", "entity_coverage", "hybrid")

        Returns:
            List of SupportingFact objects
        """
        # Step 1: Extract candidate sentences
        candidate_facts = self._extract_candidate_sentences(
            question,
            entities,
            gold_documents
        )

        if not candidate_facts:
            return []

        # Step 2: Select minimal set based on strategy
        if strategy == "llm_ranked":
            supporting_facts = self._llm_select_facts(question, candidate_facts)
        elif strategy == "entity_coverage":
            supporting_facts = self._entity_coverage_select(question, entities, candidate_facts)
        elif strategy == "hybrid":
            supporting_facts = self._hybrid_select(question, entities, candidate_facts)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return supporting_facts

    def _extract_candidate_sentences(
        self,
        question: str,
        entities: List[str],
        gold_documents: Dict[str, Any]
    ) -> List[SupportingFact]:
        """
        Extract candidate sentences from gold documents

        Prioritizes:
        1. Sentences containing question entities
        2. Sentences with relation annotations (YGD/NGD)
        """
        candidates = []

        # Extract question keywords (entities + important terms)
        question_lower = question.lower()
        entities_lower = [e.lower() for e in entities]

        for pmcid, doc_content in gold_documents.items():
            if "sentences" not in doc_content:
                continue

            for sent_data in doc_content["sentences"]:
                sid = sent_data["sid"]
                text = sent_data["text"]
                text_lower = text.lower()

                # Check if sentence contains entities
                sent_entities = [
                    e for e in entities
                    if e.lower() in text_lower
                ]

                # Check if sentence has important keywords
                has_keywords = any(
                    keyword in text_lower
                    for keyword in ["associated", "mutation", "overexpressed", "relation"]
                )

                # Include if:
                # 1. Contains entities, OR
                # 2. Has keywords, OR
                # 3. Is in gold papers (assume relevance)
                if sent_entities or has_keywords:
                    # Check if has relation (simplified check)
                    has_relation = any(
                        word in text_lower
                        for word in ["associated", "related", "mutation", "overexpressed"]
                    )

                    fact = SupportingFact(
                        pmcid=pmcid,
                        sid=sid,
                        text=text,
                        entities=sent_entities,
                        has_relation=has_relation
                    )
                    candidates.append(fact)

        return candidates

    def _llm_select_facts(
        self,
        question: str,
        candidates: List[SupportingFact]
    ) -> List[SupportingFact]:
        """
        Use LLM to select minimal supporting fact set

        This is the most accurate but slowest method.
        """
        if not candidates:
            return []

        # Format candidates for LLM
        candidates_text = self._format_candidates_for_llm(candidates)

        # Build prompt
        prompt = f"""You are an expert at extracting minimal supporting facts for question answering.

Question: {question}

Candidate Sentences:
{candidates_text}

Task: Select the MINIMAL set of sentences needed to answer the question.

Requirements:
1. Choose the fewest sentences possible
2. Every selected sentence must be necessary
3. If removing any sentence makes the question unanswerable, keep it
4. Prioritize sentences with direct relationships
5. Output ONLY a JSON list of sentence IDs (e.g., [0, 2, 5])

Selected Sentence IDs:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=100
            )

            # Parse response
            result_text = response.choices[0].message.content.strip()

            # Extract list from response
            match = re.search(r'\[.*?\]', result_text)
            if match:
                selected_indices = eval(match.group())
            else:
                # Fallback: try to parse numbers
                numbers = re.findall(r'\d+', result_text)
                selected_indices = [int(n) for n in numbers if 0 <= int(n) < len(candidates)]

            # Select facts
            selected_facts = [
                candidates[i] for i in selected_indices
                if 0 <= i < len(candidates)
            ]

            return selected_facts

        except Exception as e:
            print(f"⚠️  LLM selection failed: {e}")
            # Fallback: return top 3 candidates
            return candidates[:3]

    def _entity_coverage_select(
        self,
        question: str,
        entities: List[str],
        candidates: List[SupportingFact]
    ) -> List[SupportingFact]:
        """
        Select facts based on entity coverage (heuristic, fast)

        Strategy:
        1. Prioritize sentences with multiple entities
        2. Prioritize sentences with relations
        3. Ensure all entities are covered
        """
        if not candidates:
            return []

        # Sort candidates by:
        # 1. Number of entities (descending)
        # 2. Has relation (descending)
        sorted_candidates = sorted(
            candidates,
            key=lambda f: (len(f.entities), f.has_relation),
            reverse=True
        )

        # Greedily select until all entities covered
        selected = []
        covered_entities = set()

        for fact in sorted_candidates:
            # Add uncovered entities
            new_entities = set(fact.entities) - covered_entities

            # Select if:
            # 1. Adds new entities, OR
            # 2. Has relation and we have < 3 facts
            if new_entities or (fact.has_relation and len(selected) < 3):
                selected.append(fact)
                covered_entities.update(fact.entities)

            # Stop if we have enough facts and all entities covered
            if len(selected) >= 3 and covered_entities >= set(entities):
                break

        return selected

    def _hybrid_select(
        self,
        question: str,
        entities: List[str],
        candidates: List[SupportingFact]
    ) -> List[SupportingFact]:
        """
        Hybrid approach: entity coverage + LLM refinement

        Strategy:
        1. Use entity coverage to get top candidates
        2. Use LLM to refine selection
        """
        # Step 1: Get top candidates via entity coverage
        top_candidates = self._entity_coverage_select(question, entities, candidates)

        if len(top_candidates) <= 3:
            # Already minimal, return as-is
            return top_candidates

        # Step 2: Use LLM to refine top candidates
        return self._llm_select_facts(question, top_candidates)

    def validate_minimization(
        self,
        question: str,
        supporting_facts: List[SupportingFact],
        use_llm: bool = False
    ) -> MinimizationResult:
        """
        Validate that supporting facts are minimal

        Tests: Can any sentence be removed without making the question unanswerable?

        Args:
            question: Question text
            supporting_facts: List of supporting facts
            use_llm: Whether to use LLM for validation (slower but more accurate)

        Returns:
            MinimizationResult object
        """
        if not supporting_facts:
            return MinimizationResult(
                is_minimized=True,
                removed_sentences=[],
                necessary_sentences=[],
                validation_details=[]
            )

        validation_details = []
        removable_indices = []
        necessary_indices = []

        for i, fact in enumerate(supporting_facts):
            # Test: Can we answer question without this fact?
            remaining_facts = [f for j, f in enumerate(supporting_facts) if j != i]

            is_removable = self._test_removability(
                question,
                fact,
                remaining_facts,
                use_llm=use_llm
            )

            validation_details.append({
                "index": i,
                "fact": fact.text[:100] + "...",
                "is_removable": is_removable
            })

            if is_removable:
                removable_indices.append(i)
            else:
                necessary_indices.append(i)

        is_minimized = len(removable_indices) == 0

        return MinimizationResult(
            is_minimized=is_minimized,
            removed_sentences=removable_indices,
            necessary_sentences=necessary_indices,
            validation_details=validation_details
        )

    def _test_removability(
        self,
        question: str,
        fact_to_remove: SupportingFact,
        remaining_facts: List[SupportingFact],
        use_llm: bool = False
    ) -> bool:
        """
        Test if a fact can be removed

        Heuristic: Fact is removable if:
        1. Remaining facts cover all entities in this fact, OR
        2. Remaining facts have relations covering the same topic
        """
        if use_llm:
            return self._llm_test_removability(question, fact_to_remove, remaining_facts)

        # Heuristic test
        entities_in_fact = set(fact_to_remove.entities)

        # Check if remaining facts cover these entities
        entities_covered = set()
        for fact in remaining_facts:
            entities_covered.update(fact.entities)

        # If all entities are covered by other facts, this one might be removable
        return entities_in_fact.issubset(entities_covered)

    def _llm_test_removability(
        self,
        question: str,
        fact_to_remove: SupportingFact,
        remaining_facts: List[SupportingFact]
    ) -> bool:
        """Use LLM to test if fact can be removed"""
        remaining_text = "\n".join([f.text for f in remaining_facts])

        prompt = f"""Question: {question}

Sentence to Remove: {fact_to_remove.text}

Remaining Sentences:
{remaining_text}

Can the question be answered WITHOUT the sentence to remove?
Answer ONLY "yes" or "no"."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10
            )

            result = response.choices[0].message.content.strip().lower()
            return "yes" in result

        except Exception:
            # Fallback: assume not removable
            return False

    def verify_entity_coverage(
        self,
        question_entities: List[str],
        supporting_facts: List[SupportingFact]
    ) -> Tuple[bool, List[str]]:
        """
        Verify that all question entities are covered in supporting facts

        Returns:
            (is_covered, list of missing entities)
        """
        covered_entities = set()

        for fact in supporting_facts:
            covered_entities.update(fact.entities)

        missing_entities = [
            e for e in question_entities
            if e not in covered_entities
        ]

        is_covered = len(missing_entities) == 0

        return is_covered, missing_entities

    def _format_candidates_for_llm(self, candidates: List[SupportingFact]) -> str:
        """Format candidates for LLM input"""
        formatted = []

        for i, fact in enumerate(candidates):
            entities_str = ", ".join(fact.entities)
            relation_str = "[HAS_RELATION]" if fact.has_relation else ""
            formatted.append(
                f"[{i}] PMCID={fact.pmcid}, SID={fact.sid}\n"
                f"    Entities: {entities_str} {relation_str}\n"
                f"    Text: {fact.text}"
            )

        return "\n\n".join(formatted)

    def export_supporting_facts(
        self,
        supporting_facts: List[SupportingFact],
        output_path: str
    ) -> None:
        """Export supporting facts to JSON"""
        import json
        from pathlib import Path

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "num_facts": len(supporting_facts),
            "facts": [fact.to_dict() for fact in supporting_facts]
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"✓ Exported {len(supporting_facts)} supporting facts to {output_path}")


if __name__ == "__main__":
    # Test the supporting fact extractor
    from src.agents.doc_retriever import DocumentRetriever
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph
    print("🔧 Building knowledge graph...")
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Retrieve context
    print("📚 Retrieving documents...")
    retriever = DocumentRetriever(kg_builder=kg_builder)

    question = "How do BRCA1 and TP53 differ in their roles in breast cancer?"
    entities = ["BRCA1", "TP53", "breast cancer"]

    context = retriever.retrieve_context(
        question=question,
        entities=entities,
        num_gold_min=2,
        num_gold_max=3,
        num_noise=2
    )

    # Extract supporting facts
    print("🔍 Extracting supporting facts...")
    extractor = SupportingFactExtractor()

    supporting_facts = extractor.extract_supporting_facts(
        question=question,
        entities=entities,
        gold_documents=context.gold_documents,
        strategy="entity_coverage"
    )

    print(f"\n✓ Extracted {len(supporting_facts)} supporting facts:")
    for i, fact in enumerate(supporting_facts):
        print(f"  [{i}] {fact.pmcid}:{fact.sid}")
        print(f"      Entities: {fact.entities}")
        print(f"      Text: {fact.text[:100]}...")

    # Validate minimization
    print("\n🔬 Validating minimization...")
    result = extractor.validate_minimization(question, supporting_facts)

    print(f"  Is minimized: {result.is_minimized}")
    print(f"  Necessary sentences: {len(result.necessary_sentences)}")
    print(f"  Removable sentences: {len(result.removed_sentences)}")

    # Verify entity coverage
    print("\n🎯 Verifying entity coverage...")
    is_covered, missing = extractor.verify_entity_coverage(entities, supporting_facts)

    print(f"  Entity coverage: {is_covered}")
    if missing:
        print(f"  Missing entities: {missing}")

    # Export
    extractor.export_supporting_facts(supporting_facts, "data/interim/supporting_facts.json")
