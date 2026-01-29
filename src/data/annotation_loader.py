"""
Annotation Loader for Europe PMC Corpus

Loads and filters expert annotations from ner_rel_fulltext_full.json.

Data structure:
{
  "PMC1234567": {
    "annotations": [
      {
        "sid": 0,
        "sent": "Sentence text...",
        "section": "TITLE",
        "ner": [[start, end, "text", "GP"], ...],
        "rel": "YGD" or "NGD" or null
      },
      ...
    ],
    "doc_len": 5234
  },
  ...
}

Usage:
    from src.data.annotation_loader import AnnotationLoader

    loader = AnnotationLoader("annotations/JSON/ner_rel_fulltext_full.json")
    entities = loader.get_entities("PMC1234567")
    relations = loader.get_relations("PMC1234567")
    stats = loader.get_statistics()
"""

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class Entity:
    """Entity annotation"""
    text: str
    type: str  # GP, DS, OG
    start: int
    end: int
    pmcid: str
    sid: int
    sentence: str

    def __str__(self) -> str:
        return f"{self.type}:{self.text}"


@dataclass
class Relation:
    """Relation annotation"""
    arg1: str  # First entity text
    arg2: str  # Second entity text
    rel_type: str  # YGD, NGD
    pmcid: str
    sid: int
    sentence: str

    def __str__(self) -> str:
        return f"{self.arg1} --{self.rel_type}--> {self.arg2}"


@dataclass
class SentenceAnnotation:
    """Sentence-level annotation"""
    pmcid: str
    sid: int
    text: str
    section: str
    entities: List[Entity]
    relation: Optional[str]  # YGD, NGD, or None


class AnnotationLoader:
    """
    Load and filter Europe PMC annotations

    Features:
    - Load all annotations from JSON
    - Filter by PMCID
    - Extract entities by type
    - Extract relations with metadata
    - Statistics and validation
    """

    def __init__(self, annotations_path: str = "annotations/JSON/ner_rel_fulltext_full.json"):
        """
        Initialize annotation loader

        Args:
            annotations_path: Path to annotations JSON file
        """
        self.annotations_path = Path(annotations_path)

        if not self.annotations_path.exists():
            raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

        # Load annotations
        with open(self.annotations_path, 'r') as f:
            self.data = json.load(f)

        # Build indexes
        self._entity_index: Optional[Dict[str, Dict[str, Set[str]]]] = None
        self._relation_index: Optional[Dict[str, List[Relation]]] = None

    @property
    def pmcids(self) -> List[str]:
        """Get all PMC IDs"""
        return list(self.data.keys())

    def get_doc_len(self, pmcid: str) -> int:
        """Get document length"""
        if pmcid not in self.data:
            raise KeyError(f"PMCID {pmcid} not found")

        return self.data[pmcid].get("doc_len", 0)

    def get_annotations(self, pmcid: str) -> List[Dict]:
        """
        Get all annotations for a PMCID

        Args:
            pmcid: PMC ID

        Returns:
            List of annotation dictionaries

        Raises:
            KeyError: If PMCID not found
        """
        if pmcid not in self.data:
            raise KeyError(f"PMCID {pmcid} not found")

        return self.data[pmcid]["annotations"]

    def get_entities(self, pmcid: str, entity_type: Optional[str] = None) -> List[Entity]:
        """
        Get entities for a PMCID

        Args:
            pmcid: PMC ID
            entity_type: Filter by entity type (GP, DS, OG). If None, returns all.

        Returns:
            List of Entity objects
        """
        annotations = self.get_annotations(pmcid)
        entities = []

        for ann in annotations:
            sid = ann.get("sid")
            sentence = ann.get("sent", "")
            ner_list = ann.get("ner") or []

            for ner in ner_list:
                if len(ner) >= 4:
                    start, end, text, etype = ner[0], ner[1], ner[2], ner[3]

                    # Filter by type if specified
                    if entity_type is None or etype == entity_type:
                        entities.append(Entity(
                            text=text,
                            type=etype,
                            start=start,
                            end=end,
                            pmcid=pmcid,
                            sid=sid,
                            sentence=sentence
                        ))

        return entities

    def get_relations(self, pmcid: str, rel_type: Optional[str] = None) -> List[Relation]:
        """
        Get relations for a PMCID

        Args:
            pmcid: PMC ID
            rel_type: Filter by relation type (YGD, NGD). If None, returns all.

        Returns:
            List of Relation objects
        """
        annotations = self.get_annotations(pmcid)
        relations = []

        for ann in annotations:
            rel = ann.get("rel")

            # Skip if no relation or type doesn't match
            if not rel or (rel_type is not None and rel != rel_type):
                continue

            sid = ann.get("sid")
            sentence = ann.get("sent", "")
            ner_list = ann.get("ner") or []

            # Extract entities
            entities = [ner[2] for ner in ner_list if len(ner) >= 4]

            # Create relation (assumes binary relation between first two entities)
            if len(entities) >= 2:
                relations.append(Relation(
                    arg1=entities[0],
                    arg2=entities[1],
                    rel_type=rel,
                    pmcid=pmcid,
                    sid=sid,
                    sentence=sentence
                ))

        return relations

    def get_sentence_annotation(self, pmcid: str, sid: int) -> Optional[SentenceAnnotation]:
        """
        Get annotation for a specific sentence

        Args:
            pmcid: PMC ID
            sid: Sentence ID

        Returns:
            SentenceAnnotation object or None if not found
        """
        annotations = self.get_annotations(pmcid)

        for ann in annotations:
            if ann.get("sid") == sid:
                # Extract entities
                ner_list = ann.get("ner") or []
                entities = [
                    Entity(
                        text=ner[2],
                        type=ner[3],
                        start=ner[0],
                        end=ner[1],
                        pmcid=pmcid,
                        sid=sid,
                        sentence=ann.get("sent", "")
                    )
                    for ner in ner_list
                    if len(ner) >= 4
                ]

                return SentenceAnnotation(
                    pmcid=pmcid,
                    sid=sid,
                    text=ann.get("sent", ""),
                    section=ann.get("section", ""),
                    entities=entities,
                    relation=ann.get("rel")
                )

        return None

    def build_entity_index(self) -> Dict[str, Dict[str, Set[str]]]:
        """
        Build entity index: entity_type -> entity_text -> {PMCIDs}

        Returns:
            Dictionary mapping entity_type -> entity_text -> set of PMCIDs
        """
        if self._entity_index is not None:
            return self._entity_index

        index = {
            "GP": defaultdict(set),
            "DS": defaultdict(set),
            "OG": defaultdict(set)
        }

        for pmcid in self.pmcids:
            for entity_type in ["GP", "DS", "OG"]:
                entities = self.get_entities(pmcid, entity_type)
                for entity in entities:
                    index[entity_type][entity.text].add(pmcid)

        # Convert to regular dicts
        self._entity_index = {
            etype: dict(ent_map)
            for etype, ent_map in index.items()
        }

        return self._entity_index

    def get_pmcids_for_entity(self, entity_text: str, entity_type: str) -> Set[str]:
        """
        Get PMCIDs containing a specific entity

        Args:
            entity_text: Entity text
            entity_type: Entity type (GP, DS, OG)

        Returns:
            Set of PMCIDs
        """
        index = self.build_entity_index()

        if entity_type not in index:
            return set()

        return index[entity_type].get(entity_text, set())

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the annotation dataset

        Returns:
            Dictionary with statistics
        """
        total_annotations = 0
        total_relations = 0
        entity_counts = defaultdict(int)
        relation_counts = defaultdict(int)

        for pmcid in self.pmcids:
            annotations = self.get_annotations(pmcid)
            total_annotations += len(annotations)

            for ann in annotations:
                # Count entities
                ner_list = ann.get("ner") or []
                for ner in ner_list:
                    if len(ner) >= 4:
                        entity_type = ner[3]
                        entity_counts[entity_type] += 1

                # Count relations
                rel = ann.get("rel")
                if rel:
                    total_relations += 1
                    relation_counts[rel] += 1

        return {
            "total_pmcids": len(self.pmcids),
            "total_annotations": total_annotations,
            "total_relations": total_relations,
            "entity_counts": dict(entity_counts),
            "relation_counts": dict(relation_counts),
            "avg_annotations_per_pmcid": total_annotations / len(self.pmcids),
            "avg_relations_per_pmcid": total_relations / len(self.pmcids),
        }

    def filter_by_entity_set(
        self,
        entities: Set[str],
        entity_types: Optional[Set[str]] = None
    ) -> Set[str]:
        """
        Find PMCIDs containing all specified entities

        Args:
            entities: Set of entity texts to search for
            entity_types: Optional set of entity types to filter by

        Returns:
            Set of PMCIDs containing all entities
        """
        index = self.build_entity_index()

        # Find PMCIDs for each entity
        pmcid_sets = []

        for entity_text in entities:
            found = False

            # Search across all entity types (or specified types)
            search_types = entity_types or ["GP", "DS", "OG"]

            for entity_type in search_types:
                if entity_type in index and entity_text in index[entity_type]:
                    pmcid_sets.append(index[entity_type][entity_text])
                    found = True
                    break

            if not found:
                # Entity not found anywhere
                return set()

        # Intersection of all PMCID sets
        if pmcid_sets:
            return set.intersection(*pmcid_sets)

        return set()


if __name__ == "__main__":
    # Test the annotation loader
    loader = AnnotationLoader("annotations/JSON/ner_rel_fulltext_full.json")

    print("=" * 60)
    print("Annotation Loader Test")
    print("=" * 60)

    # Test: Get statistics
    stats = loader.get_statistics()
    print(f"\n✓ Dataset Statistics:")
    print(f"  Total PMCIDs: {stats['total_pmcids']}")
    print(f"  Total Annotations: {stats['total_annotations']}")
    print(f"  Total Relations: {stats['total_relations']}")
    print(f"  Entity Counts: {stats['entity_counts']}")
    print(f"  Relation Counts: {stats['relation_counts']}")
    print(f"  Avg Annotations/PMCID: {stats['avg_annotations_per_pmcid']:.1f}")

    # Test: Get entities for a PMCID
    pmcid = loader.pmcids[0]
    entities = loader.get_entities(pmcid)
    print(f"\n✓ Entities for {pmcid}:")
    print(f"  Total: {len(entities)}")
    print(f"  By Type:")
    for etype in ["GP", "DS", "OG"]:
        count = len([e for e in entities if e.type == etype])
        print(f"    {etype}: {count}")

    # Test: Get relations for a PMCID
    # Find a PMCID with relations
    for test_pmcid in loader.pmcids[:10]:
        relations = loader.get_relations(test_pmcid)
        if relations:
            print(f"\n✓ Relations for {test_pmcid}:")
            print(f"  Total: {len(relations)}")
            print(f"  Sample: {relations[0]}")
            break

    # Test: Entity index
    index = loader.build_entity_index()
    print(f"\n✓ Entity Index:")
    print(f"  GP Entities: {len(index['GP'])}")
    print(f"  DS Entities: {len(index['DS'])}")
    print(f"  OG Entities: {len(index['OG'])}")

    # Test: Find PMCIDs for an entity
    if index['GP']:
        sample_entity = list(index['GP'].keys())[0]
        pmcids = loader.get_pmcids_for_entity(sample_entity, "GP")
        print(f"\n✓ PMCIDs containing '{sample_entity}': {len(pmcids)}")
