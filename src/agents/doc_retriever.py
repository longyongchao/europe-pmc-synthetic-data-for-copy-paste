"""
Document Retriever with Noise Injection

Retrieves relevant documents (gold papers) based on question entities and
intelligently selects noise papers to create challenging retrieval contexts.

Strategies:
- Strategy 1: Same entities but unrelated relations
- Strategy 2: Jaccard similarity-based selection (0.3-0.6)

Usage:
    from src.agents.doc_retriever import DocumentRetriever
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph first
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Retrieve documents
    retriever = DocumentRetriever(kg_builder=kg_builder)

    context = retriever.retrieve_context(
        question="How do BRCA1 and TP53 differ in breast cancer?",
        entities=["BRCA1", "TP53", "breast cancer"],
        num_noise=2
    )
"""

import random
import json
from pathlib import Path
from typing import Dict, List, Set, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

from src.agents.kg_builder import KnowledgeGraphBuilder
from src.data.xml_parser import SentencisedXMLParser
from src.data.annotation_loader import AnnotationLoader


class NoiseStrategy(Enum):
    """Noise paper selection strategies"""
    SAME_ENTITIES_UNRELATED = "same_entities_unrelated"  # Same entities, unrelated relations
    JACCARD_SIMILARITY = "jaccard_similarity"  # Jaccard similarity 0.3-0.6
    RANDOM = "random"  # Random selection


@dataclass
class RetrievedContext:
    """Retrieved document context"""
    question: str
    entities: List[str]

    # Gold papers
    gold_papers: List[str]
    gold_documents: Dict[str, Any]

    # Noise papers
    noise_papers: List[str]
    noise_documents: Dict[str, Any]

    # All papers
    all_papers: List[str]

    # Metadata
    noise_strategy: str
    gold_paper_stats: Dict[str, int]
    noise_paper_stats: Dict[str, int]

    @property
    def num_gold_papers(self) -> int:
        """Number of gold papers"""
        return len(self.gold_papers)

    @property
    def num_noise_papers(self) -> int:
        """Number of noise papers"""
        return len(self.noise_papers)

    @property
    def total_papers(self) -> int:
        """Total number of papers"""
        return len(self.all_papers)


@dataclass
class DocumentStats:
    """Statistics for a document"""
    pmcid: str
    num_entities: int
    num_relations: int
    entities: Set[str]
    relations: List[str]


class DocumentRetriever:
    """
    Retrieve documents with intelligent noise injection

    Features:
    - Retrieve gold papers based on entity index
    - Implement noise paper selection strategies:
      - Strategy 1: Same entities, unrelated relations
      - Strategy 2: Jaccard similarity-based selection (0.3-0.6)
    - Load sentence-level text from Sentencised XML
    - Balance context size (2-5 gold, 1-3 noise papers)
    """

    def __init__(
        self,
        kg_builder: KnowledgeGraphBuilder,
        xml_parser: Optional[SentencisedXMLParser] = None,
        annotation_loader: Optional[AnnotationLoader] = None
    ):
        """
        Initialize document retriever

        Args:
            kg_builder: KnowledgeGraphBuilder instance (must be built)
            xml_parser: SentencisedXMLParser instance (creates new if None)
            annotation_loader: AnnotationLoader instance (creates new if None)
        """
        # Validate knowledge graph is built
        # Check if entity_index has actual entities (not just empty structure)
        has_entities = any(
            len(entities) > 0
            for entities in kg_builder.entity_index.values()
        )
        if not has_entities:
            raise ValueError("Knowledge graph must be built before initializing DocumentRetriever")

        self.kg_builder = kg_builder

        # Initialize XML parser
        if xml_parser is None:
            xml_parser = SentencisedXMLParser("articles/Sentencised/")
        self.xml_parser = xml_parser

        # Initialize annotation loader
        if annotation_loader is None:
            annotation_loader = AnnotationLoader("annotations/JSON/ner_rel_fulltext_full.json")
        self.annotation_loader = annotation_loader

        # Build document statistics cache
        self._doc_stats_cache: Dict[str, DocumentStats] = {}
        self._build_document_stats_cache()

    def retrieve_context(
        self,
        question: str,
        entities: List[str],
        num_gold_min: int = 2,
        num_gold_max: int = 5,
        num_noise: int = 2,
        noise_strategy: NoiseStrategy = NoiseStrategy.JACCARD_SIMILARITY,
        load_sentences: bool = True
    ) -> RetrievedContext:
        """
        Retrieve document context with noise injection

        Args:
            question: Question text
            entities: List of entities in the question
            num_gold_min: Minimum number of gold papers
            num_gold_max: Maximum number of gold papers
            num_noise: Number of noise papers
            noise_strategy: Strategy for selecting noise papers
            load_sentences: Whether to load sentence text

        Returns:
            RetrievedContext object
        """
        # Step 1: Retrieve gold papers
        gold_papers = self._retrieve_gold_papers(
            entities,
            min_papers=num_gold_min,
            max_papers=num_gold_max
        )

        if not gold_papers:
            raise ValueError(f"No gold papers found for entities: {entities}")

        # Step 2: Select noise papers
        noise_papers = self._select_noise_papers(
            entities,
            gold_papers,
            num_noise=num_noise,
            strategy=noise_strategy
        )

        # Step 3: Load document content
        gold_documents = {}
        noise_documents = {}

        if load_sentences:
            gold_documents = self._load_documents(gold_papers)
            noise_documents = self._load_documents(noise_papers)

        # Step 4: Compute statistics
        gold_stats = self._compute_paper_stats(gold_papers, entities)
        noise_stats = self._compute_paper_stats(noise_papers, entities)

        # Step 5: Create context
        all_papers = gold_papers + noise_papers

        context = RetrievedContext(
            question=question,
            entities=entities,
            gold_papers=gold_papers,
            gold_documents=gold_documents,
            noise_papers=noise_papers,
            noise_documents=noise_documents,
            all_papers=all_papers,
            noise_strategy=noise_strategy.value,
            gold_paper_stats=gold_stats,
            noise_paper_stats=noise_stats
        )

        return context

    def _retrieve_gold_papers(
        self,
        entities: List[str],
        min_papers: int = 2,
        max_papers: int = 5
    ) -> List[str]:
        """
        Retrieve gold papers based on entities

        Args:
            entities: List of entities
            min_papers: Minimum number of papers to retrieve
            max_papers: Maximum number of papers to retrieve

        Returns:
            List of PMC IDs
        """
        # Get documents for each entity
        paper_sets = []

        for entity in entities:
            docs = self._get_documents_for_entity(entity)
            if docs:
                paper_sets.append(docs)

        if not paper_sets:
            return []

        # Intersection (papers containing all entities)
        if len(paper_sets) >= 2:
            gold_papers = set.intersection(*paper_sets)
        else:
            gold_papers = paper_sets[0] if paper_sets else set()

        # If intersection is too small, use union
        if len(gold_papers) < min_papers:
            gold_papers = set.union(*paper_sets)

        # Convert to list and limit
        gold_papers_list = list(gold_papers)

        # Randomly sample if too many
        if len(gold_papers_list) > max_papers:
            gold_papers_list = random.sample(gold_papers_list, max_papers)

        return gold_papers_list

    def _select_noise_papers(
        self,
        entities: List[str],
        gold_papers: List[str],
        num_noise: int = 2,
        strategy: NoiseStrategy = NoiseStrategy.JACCARD_SIMILARITY
    ) -> List[str]:
        """
        Select noise papers using specified strategy

        Args:
            entities: List of entities
            gold_papers: List of gold paper PMC IDs
            num_noise: Number of noise papers to select
            strategy: Noise selection strategy

        Returns:
            List of noise paper PMC IDs
        """
        if strategy == NoiseStrategy.SAME_ENTITIES_UNRELATED:
            return self._select_noise_same_entities(entities, gold_papers, num_noise)
        elif strategy == NoiseStrategy.JACCARD_SIMILARITY:
            return self._select_noise_jaccard(entities, gold_papers, num_noise)
        elif strategy == NoiseStrategy.RANDOM:
            return self._select_noise_random(entities, gold_papers, num_noise)
        else:
            raise ValueError(f"Unknown noise strategy: {strategy}")

    def _select_noise_same_entities(
        self,
        entities: List[str],
        gold_papers: List[str],
        num_noise: int
    ) -> List[str]:
        """
        Select noise papers with same entities but unrelated relations

        Strategy: Find papers that contain the entities but have NGD (no relation)
        annotations instead of YGD (yes relation).
        """
        noise_candidates = []

        for entity in entities:
            docs = self._get_documents_for_entity(entity)

            for pmcid in docs:
                if pmcid in gold_papers:
                    continue

                # Check if this paper has NGD relations for the entity
                stats = self._doc_stats_cache.get(pmcid)
                if stats and entity in stats.entities:
                    # Prioritize papers with NGD relations
                    if "NGD" in stats.relations:
                        noise_candidates.append(pmcid)

        # Deduplicate
        noise_candidates = list(set(noise_candidates))

        # Sample
        if len(noise_candidates) > num_noise:
            noise_candidates = random.sample(noise_candidates, num_noise)

        return noise_candidates[:num_noise]

    def _select_noise_jaccard(
        self,
        entities: List[str],
        gold_papers: List[str],
        num_noise: int,
        min_similarity: float = 0.3,
        max_similarity: float = 0.6
    ) -> List[str]:
        """
        Select noise papers based on Jaccard similarity

        Strategy: Calculate Jaccard similarity between gold paper entities and
        candidate paper entities. Select papers in the range [0.3, 0.6].
        """
        # Get gold paper entity sets
        gold_entity_sets = []
        for pmcid in gold_papers:
            stats = self._doc_stats_cache.get(pmcid)
            if stats:
                gold_entity_sets.append(stats.entities)

        # Average gold entity set
        if gold_entity_sets:
            avg_gold_entities = set.union(*gold_entity_sets)
        else:
            avg_gold_entities = set(entities)

        candidates = []

        for pmcid, stats in self._doc_stats_cache.items():
            if pmcid in gold_papers:
                continue

            # Calculate Jaccard similarity
            candidate_entities = stats.entities
            intersection = len(avg_gold_entities & candidate_entities)
            union = len(avg_gold_entities | candidate_entities)

            if union > 0:
                jaccard = intersection / union
            else:
                jaccard = 0.0

            # Check if in range
            if min_similarity <= jaccard <= max_similarity:
                candidates.append((pmcid, jaccard))

        # Sort by similarity (prefer mid-range)
        candidates.sort(key=lambda x: abs(x[1] - (min_similarity + max_similarity) / 2))

        # Select top candidates
        noise_papers = [c[0] for c in candidates[:num_noise]]

        return noise_papers

    def _select_noise_random(
        self,
        entities: List[str],
        gold_papers: List[str],
        num_noise: int
    ) -> List[str]:
        """Randomly select noise papers"""
        all_papers = set(self._doc_stats_cache.keys())
        available = list(all_papers - set(gold_papers))

        if len(available) > num_noise:
            available = random.sample(available, num_noise)

        return available

    def _get_documents_for_entity(self, entity: str) -> Set[str]:
        """Get documents containing an entity"""
        # Try each entity type
        for entity_type in ["GP", "DS", "OG"]:
            docs = self.kg_builder.get_entity_documents(entity, entity_type)
            if docs:
                return docs

        return set()

    def _load_documents(self, pmcids: List[str]) -> Dict[str, Any]:
        """
        Load document content from XML

        Args:
            pmcids: List of PMC IDs

        Returns:
            Dictionary mapping PMCID to document content
        """
        documents = {}

        for pmcid in pmcids:
            try:
                # Get all sentences
                sentences_dict = self.xml_parser.get_all_sentences(pmcid, use_cache=True)

                # Convert to list format
                sentences = [
                    {"sid": sid, "text": text}
                    for sid, text in sentences_dict.items()
                ]

                documents[pmcid] = {
                    "pmcid": pmcid,
                    "sentences": sentences,
                    "num_sentences": len(sentences)
                }

            except Exception as e:
                print(f"⚠️  Warning: Failed to load {pmcid}: {e}")
                documents[pmcid] = {
                    "pmcid": pmcid,
                    "sentences": [],
                    "num_sentences": 0,
                    "error": str(e)
                }

        return documents

    def _build_document_stats_cache(self) -> None:
        """Build cache of document statistics"""
        for pmcid in self.kg_builder.pmcids:
            try:
                # Get entities
                entities_set = set()
                for entity_type in ["GP", "DS", "OG"]:
                    docs = self.kg_builder.entity_index[entity_type]
                    for entity, pmcids in docs.items():
                        if pmcid in pmcids:
                            entities_set.add(entity)

                # Get relations
                relations = self.annotation_loader.get_relations(pmcid)
                relation_types = [r.rel_type for r in relations]

                # Create stats
                stats = DocumentStats(
                    pmcid=pmcid,
                    num_entities=len(entities_set),
                    num_relations=len(relations),
                    entities=entities_set,
                    relations=relation_types
                )

                self._doc_stats_cache[pmcid] = stats

            except Exception as e:
                print(f"⚠️  Warning: Failed to build stats for {pmcid}: {e}")

    def _compute_paper_stats(
        self,
        pmcids: List[str],
        entities: List[str]
    ) -> Dict[str, int]:
        """
        Compute statistics for papers

        Args:
            pmcids: List of PMC IDs
            entities: List of entities to check for

        Returns:
            Dictionary with statistics
        """
        total_entities = 0
        total_relations = 0
        papers_with_entities = 0

        for pmcid in pmcids:
            stats = self._doc_stats_cache.get(pmcid)
            if stats:
                total_entities += stats.num_entities
                total_relations += stats.num_relations

                # Check if contains any query entities
                if any(e in stats.entities for e in entities):
                    papers_with_entities += 1

        return {
            "num_papers": len(pmcids),
            "total_entities": total_entities,
            "total_relations": total_relations,
            "avg_entities_per_paper": total_entities / len(pmcids) if pmcids else 0,
            "avg_relations_per_paper": total_relations / len(pmcids) if pmcids else 0,
            "papers_with_query_entities": papers_with_entities
        }

    def export_context(
        self,
        context: RetrievedContext,
        output_path: str
    ) -> None:
        """
        Export retrieved context to JSON

        Args:
            context: RetrievedContext object
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        context_dict = {
            "question": context.question,
            "entities": context.entities,
            "gold_papers": context.gold_papers,
            "noise_papers": context.noise_papers,
            "all_papers": context.all_papers,
            "num_gold_papers": context.num_gold_papers,
            "num_noise_papers": context.num_noise_papers,
            "total_papers": context.total_papers,
            "noise_strategy": context.noise_strategy,
            "gold_paper_stats": context.gold_paper_stats,
            "noise_paper_stats": context.noise_paper_stats,
            "documents": {
                **context.gold_documents,
                **context.noise_documents
            }
        }

        with open(output_path, 'w') as f:
            json.dump(context_dict, f, indent=2, ensure_ascii=False)

        print(f"✓ Context exported to {output_path}")


if __name__ == "__main__":
    # Test the document retriever
    from src.agents.kg_builder import KnowledgeGraphBuilder

    # Build knowledge graph
    print("🔧 Building knowledge graph...")
    kg_builder = KnowledgeGraphBuilder("annotations/JSON/ner_rel_fulltext_full.json")
    kg_builder.build()

    # Initialize retriever
    print("📚 Initializing document retriever...")
    retriever = DocumentRetriever(kg_builder=kg_builder)

    # Test retrieval
    question = "How do BRCA1 and TP53 differ in their roles in breast cancer?"
    entities = ["BRCA1", "TP53", "breast cancer"]

    print(f"\n🎯 Retrieving context for question: {question}")
    print(f"   Entities: {entities}\n")

    context = retriever.retrieve_context(
        question=question,
        entities=entities,
        num_gold_min=2,
        num_gold_max=3,
        num_noise=2,
        noise_strategy=NoiseStrategy.JACCARD_SIMILARITY
    )

    print(f"✓ Retrieved {context.num_gold_papers} gold papers")
    print(f"  Gold papers: {context.gold_papers}")
    print(f"✓ Added {context.num_noise_papers} noise papers")
    print(f"  Noise papers: {context.noise_papers}")
    print(f"✓ Total: {context.total_papers} papers")

    print(f"\nGold Paper Stats:")
    for key, value in context.gold_paper_stats.items():
        print(f"  {key}: {value}")

    print(f"\nNoise Paper Stats:")
    for key, value in context.noise_paper_stats.items():
        print(f"  {key}: {value}")

    # Export
    retriever.export_context(context, "data/interim/test_context.json")
