"""
Sentencised XML Parser for Europe PMC Articles

Parses XML files with <SENT sid="N"> tags to extract sentence-level text.

Usage:
    from src.data.xml_parser import SentencisedXMLParser

    parser = SentencisedXMLParser("articles/Sentencised/")
    text = parser.get_sentence("PMC1234567", sid=42)
    all_sentences = parser.get_all_sentences("PMC1234567")
    batch = parser.load_batch(["PMC1234567", "PMC2345678"])
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from lxml import etree
from dataclasses import dataclass


@dataclass
class Sentence:
    """Sentence data structure"""
    pmcid: str
    sid: int
    text: str
    pm: str = "."  # Punctuation mark

    def __str__(self) -> str:
        return f"[{self.pmcid}:{self.sid}] {self.text}"


class SentencisedXMLParser:
    """
    Parser for sentencised Europe PMC XML articles

    Features:
    - Extract sentences by sid (sentence ID)
    - Batch loading for multiple PMCIDs
    - LRU caching for performance
    - Error handling for missing files/sentences
    """

    def __init__(self, articles_dir: str = "articles/Sentencised/", cache_size: int = 100):
        """
        Initialize parser

        Args:
            articles_dir: Path to sentencised XML articles directory
            cache_size: Maximum number of articles to cache in memory
        """
        self.articles_dir = Path(articles_dir)
        self.cache_size = cache_size

        # Simple in-memory cache (dict of {pmcid: {sid: text}})
        self._cache: Dict[str, Dict[int, str]] = {}

        # Track cache order for LRU
        self._cache_order: List[str] = []

        if not self.articles_dir.exists():
            raise FileNotFoundError(f"Articles directory not found: {articles_dir}")

    def _get_xml_path(self, pmcid: str) -> Path:
        """Get XML file path for PMCID"""
        # Remove "PMC" prefix if present
        pmcid_clean = pmcid.replace("PMC", "")
        xml_path = self.articles_dir / f"PMC{pmcid_clean}.xml"

        if not xml_path.exists():
            raise FileNotFoundError(f"XML file not found: {xml_path}")

        return xml_path

    def _parse_article(self, pmcid: str) -> Dict[int, str]:
        """
        Parse all sentences from an article

        Args:
            pmcid: PMC ID (e.g., "PMC1234567" or "1234567")

        Returns:
            Dictionary mapping sid -> sentence text
        """
        xml_path = self._get_xml_path(pmcid)

        # Parse XML
        tree = etree.parse(xml_path)
        root = tree.getroot()

        # Find all <SENT> elements
        sentences = {}

        # XPath to find all SENT elements
        for sent_elem in root.xpath(".//SENT"):
            sid_attr = sent_elem.get("sid")

            if sid_attr is None:
                continue

            try:
                sid = int(sid_attr)
            except ValueError:
                continue

            # Get text from <plain> tag or direct text
            plain_elem = sent_elem.find("plain")
            if plain_elem is not None:
                text = plain_elem.text or ""
            else:
                text = sent_elem.text or ""

            # Clean up whitespace
            text = " ".join(text.split())

            sentences[sid] = text

        return sentences

    def _update_cache(self, pmcid: str, sentences: Dict[int, str]):
        """Update LRU cache"""
        # Remove if already exists
        if pmcid in self._cache:
            self._cache_order.remove(pmcid)

        # Add to cache
        self._cache[pmcid] = sentences
        self._cache_order.append(pmcid)

        # Enforce cache size
        while len(self._cache_order) > self.cache_size:
            oldest = self._cache_order.pop(0)
            del self._cache[oldest]

    def get_sentence(self, pmcid: str, sid: int, use_cache: bool = True) -> str:
        """
        Get a specific sentence by PMCID and sentence ID

        Args:
            pmcid: PMC ID (e.g., "PMC1234567" or "1234567")
            sid: Sentence ID
            use_cache: Whether to use cached data

        Returns:
            Sentence text

        Raises:
            FileNotFoundError: If XML file not found
            KeyError: If sentence ID not found
        """
        # Check cache first
        if use_cache and pmcid in self._cache:
            sentences = self._cache[pmcid]
        else:
            # Parse article
            sentences = self._parse_article(pmcid)

            # Update cache
            if use_cache:
                self._update_cache(pmcid, sentences)

        # Get specific sentence
        if sid not in sentences:
            raise KeyError(f"Sentence {sid} not found in {pmcid}")

        return sentences[sid]

    def get_all_sentences(self, pmcid: str, use_cache: bool = True) -> Dict[int, str]:
        """
        Get all sentences from an article

        Args:
            pmcid: PMC ID
            use_cache: Whether to use cached data

        Returns:
            Dictionary mapping sid -> sentence text
        """
        # Check cache first
        if use_cache and pmcid in self._cache:
            return self._cache[pmcid].copy()

        # Parse article
        sentences = self._parse_article(pmcid)

        # Update cache
        if use_cache:
            self._update_cache(pmcid, sentences)

        return sentences.copy()

    def load_batch(self, pmcids: List[str]) -> Dict[str, Dict[int, str]]:
        """
        Load sentences for multiple PMCIDs

        Args:
            pmcids: List of PMC IDs

        Returns:
            Dictionary mapping pmcid -> {sid: text}
        """
        result = {}

        for pmcid in pmcids:
            try:
                sentences = self.get_all_sentences(pmcid, use_cache=True)
                result[pmcid] = sentences
            except FileNotFoundError as e:
                print(f"Warning: {e}")
                result[pmcid] = {}

        return result

    def get_sentence_objects(self, pmcid: str) -> List[Sentence]:
        """
        Get all sentences as Sentence objects

        Args:
            pmcid: PMC ID

        Returns:
            List of Sentence objects
        """
        sentences_dict = self.get_all_sentences(pmcid)

        return [
            Sentence(
                pmcid=pmcid,
                sid=sid,
                text=text
            )
            for sid, text in sorted(sentences_dict.items())
        ]

    def search_text(self, pmcid: str, query: str, case_sensitive: bool = False) -> List[Tuple[int, str]]:
        """
        Search for text in sentences

        Args:
            pmcid: PMC ID
            query: Search query
            case_sensitive: Whether to do case-sensitive search

        Returns:
            List of (sid, text) tuples where query is found
        """
        sentences = self.get_all_sentences(pmcid)
        results = []

        search_query = query if case_sensitive else query.lower()

        for sid, text in sentences.items():
            search_text = text if case_sensitive else text.lower()

            if search_query in search_text:
                results.append((sid, text))

        return results

    def get_article_stats(self, pmcid: str) -> Dict[str, any]:
        """
        Get statistics about an article

        Args:
            pmcid: PMC ID

        Returns:
            Dictionary with statistics
        """
        sentences = self.get_all_sentences(pmcid)

        total_chars = sum(len(text) for text in sentences.values())
        total_words = sum(len(text.split()) for text in sentences.values())

        return {
            "pmcid": pmcid,
            "num_sentences": len(sentences),
            "min_sid": min(sentences.keys()) if sentences else None,
            "max_sid": max(sentences.keys()) if sentences else None,
            "total_characters": total_chars,
            "total_words": total_words,
            "avg_sentence_length": total_chars / len(sentences) if sentences else 0,
            "avg_words_per_sentence": total_words / len(sentences) if sentences else 0,
        }

    def clear_cache(self):
        """Clear the in-memory cache"""
        self._cache.clear()
        self._cache_order.clear()

    def get_cache_info(self) -> Dict[str, any]:
        """Get cache statistics"""
        return {
            "cached_articles": len(self._cache),
            "cache_size_limit": self.cache_size,
            "cache_usage": len(self._cache) / self.cache_size if self.cache_size > 0 else 0,
            "cached_pmcids": list(self._cache.keys()),
        }


if __name__ == "__main__":
    # Test the parser
    parser = SentencisedXMLParser("articles/Sentencised/")

    # Test: Get a specific sentence
    try:
        text = parser.get_sentence("PMC1187897", sid=0)
        print(f"✓ Sentence 0: {text}")
    except Exception as e:
        print(f"✗ Error: {e}")

    # Test: Get all sentences
    try:
        sentences = parser.get_all_sentences("PMC1187897")
        print(f"\n✓ Total sentences: {len(sentences)}")
        print(f"  Sentence IDs: {list(sentences.keys())[:10]}...")
    except Exception as e:
        print(f"✗ Error: {e}")

    # Test: Get article statistics
    try:
        stats = parser.get_article_stats("PMC1187897")
        print(f"\n✓ Article Statistics:")
        print(f"  Sentences: {stats['num_sentences']}")
        print(f"  Words: {stats['total_words']}")
        print(f"  Avg words/sentence: {stats['avg_words_per_sentence']:.1f}")
    except Exception as e:
        print(f"✗ Error: {e}")

    # Test: Search
    try:
        results = parser.search_text("PMC1187897", "otitis media")
        print(f"\n✓ Search results for 'otitis media': {len(results)} matches")
        if results:
            sid, text = results[0]
            print(f"  Example [{sid}]: {text[:100]}...")
    except Exception as e:
        print(f"✗ Error: {e}")

    # Test: Cache info
    cache_info = parser.get_cache_info()
    print(f"\n✓ Cache Info: {cache_info}")
