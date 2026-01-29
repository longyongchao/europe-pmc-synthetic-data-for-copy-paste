"""
CopyPaste Answer Generator

Generates reasoning answers with verbatim evidence copying from supporting facts.
Enforces character-level matching to ensure context faithfulness.

Usage:
    from src.agents.answer_generator import AnswerGenerator
    from src.agents.fact_extractor import SupportingFactExtractor

    extractor = SupportingFactExtractor()
    facts = extractor.extract_supporting_facts(question, entities, docs)

    generator = AnswerGenerator()
    answer = generator.generate_answer(question, facts)
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from openai import OpenAI
from src.agents.fact_extractor import SupportingFact
from config.secrets import get_secret


@dataclass
class EvidenceSpan:
    """An evidence span copied from supporting facts"""
    text: str
    source_fact_index: int
    source_pmcid: str
    source_sid: int
    char_start: int
    char_end: int


@dataclass
class SyntheticAnswer:
    """Generated synthetic answer with CopyPaste format"""
    question: str
    reasoning: str  # <|think|>...</|think|>
    final_answer: str  # <|answer|>...</|answer|>

    # Metadata
    evidence_spans: List[EvidenceSpan] = field(default_factory=list)
    supporting_facts: List[Dict] = field(default_factory=list)

    # Verification
    evidence_copy_verified: bool = False
    verification_details: Dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Get full answer text (reasoning + final answer)"""
        return f"{self.reasoning}\n{self.final_answer}"


@dataclass
class VerificationResult:
    """Result of evidence copy verification"""
    is_verified: bool
    total_evidences: int
    verified_evidences: int
    failed_evidences: List[Dict[str, str]]
    char_match_rate: float


class AnswerGenerator:
    """
    Generate CopyPaste format answers with verbatim evidence copying

    Features:
    - Generate reasoning with <|EVIDENCE|> tags
    - Enforce verbatim copying from supporting facts
    - Character-level matching verification
    - Format validation (think and answer tags)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4/",
        model: str = "glm-4-plus",
        temperature: float = 0.6
    ):
        """
        Initialize answer generator

        Args:
            api_key: LLM API key (uses config if None)
            base_url: API base URL
            model: Model name
            temperature: Sampling temperature
        """
        # Initialize LLM client
        api_key = api_key or get_secret("zhipu_api_key")
        if not api_key:
            raise ValueError("API key must be provided or configured in secrets.yaml")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature

    def generate_answer(
        self,
        question: str,
        supporting_facts: List[SupportingFact],
        format_instructions: bool = True,
        verify_evidence: bool = True
    ) -> SyntheticAnswer:
        """
        Generate CopyPaste format answer

        Args:
            question: Question text
            supporting_facts: List of supporting facts
            format_instructions: Whether to include format instructions
            verify_evidence: Whether to verify evidence copying

        Returns:
            SyntheticAnswer object
        """
        # Format supporting facts
        facts_text = self._format_supporting_facts(supporting_facts)

        # Build prompt
        prompt = self._build_prompt(
            question,
            facts_text,
            format_instructions=format_instructions
        )

        # Call LLM
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=2000
            )

            answer_text = response.choices[0].message.content.strip()

            # Parse answer
            reasoning, final_answer = self._parse_answer(answer_text)

            # Create answer object
            answer = SyntheticAnswer(
                question=question,
                reasoning=reasoning,
                final_answer=final_answer,
                supporting_facts=[fact.to_dict() for fact in supporting_facts]
            )

            # Verify evidence copy
            if verify_evidence:
                verification = self.verify_evidence_copy(
                    answer,
                    supporting_facts
                )
                answer.evidence_copy_verified = verification.is_verified
                answer.verification_details = {
                    "total_evidences": verification.total_evidences,
                    "verified_evidences": verification.verified_evidences,
                    "char_match_rate": verification.char_match_rate,
                    "failed_evidences": verification.failed_evidences
                }
                answer.evidence_spans = self._extract_evidence_spans(answer, supporting_facts)

            return answer

        except Exception as e:
            raise RuntimeError(f"Answer generation failed: {e}")

    def _build_prompt(
        self,
        question: str,
        facts_text: str,
        format_instructions: bool = True
    ) -> str:
        """Build prompt for answer generation"""
        prompt = f"""You are a biomedical research assistant. Answer the following question based ONLY on the provided supporting facts.

Question: {question}

Supporting Facts:
{facts_text}

Requirements:
1. Your reasoning MUST be based ONLY on the supporting facts above
2. Copy text VERBATIM from the supporting facts using <|EVIDENCE|> tags
3. Do NOT add any external knowledge or information
4. Keep your reasoning clear and step-by-step
"""

        if format_instructions:
            prompt += """
5. Format your answer exactly as follows:
<|think|>
Your reasoning process here, with <|EVIDENCE|>verbatim text from facts</|EVIDENCE|> tags
</|think|>
<|answer|>
Your concise final answer here
</|answer|>
"""

        prompt += "\n\nGenerate your answer:"

        return prompt

    def _format_supporting_facts(self, facts: List[SupportingFact]) -> str:
        """Format supporting facts for prompt"""
        formatted = []

        for i, fact in enumerate(facts):
            formatted.append(
                f"[{i}] {fact.text}\n    (Source: {fact.pmcid}, Sentence {fact.sid})"
            )

        return "\n\n".join(formatted)

    def _parse_answer(self, answer_text: str) -> Tuple[str, str]:
        """
        Parse answer text into reasoning and final answer

        Returns:
            (reasoning, final_answer)
        """
        # Extract think section
        think_match = re.search(r'<\|?think\|?>(.*?)</\|?think\|?>', answer_text, re.DOTALL)

        if think_match:
            reasoning = think_match.group(1).strip()
        else:
            # Fallback: extract first part
            reasoning = answer_text
            if "<|answer|>" in reasoning:
                reasoning = reasoning.split("<|answer|>")[0].strip()

        # Extract answer section
        answer_match = re.search(r'<\|?answer\|?>(.*?)(?:</\|?answer\|?>|$)', answer_text, re.DOTALL)

        if answer_match:
            final_answer = f"<|answer|>{answer_match.group(1).strip()}</|answer|>"
        else:
            # Fallback: last paragraph
            parts = answer_text.split("\n\n")
            if parts:
                final_answer = f"<|answer|>{parts[-1].strip()}</|answer|>"
            else:
                final_answer = "<|answer|>Unable to parse answer</|answer|>"

        # Format reasoning with tags
        if not reasoning.startswith("<|think|>"):
            reasoning = f"<|think|>\n{reasoning}\n</|think|>"

        return reasoning, final_answer

    def verify_evidence_copy(
        self,
        answer: SyntheticAnswer,
        supporting_facts: List[SupportingFact]
    ) -> VerificationResult:
        """
        Verify that <|EVIDENCE|> text is verbatim from supporting facts

        Args:
            answer: Generated answer
            supporting_facts: List of supporting facts

        Returns:
            VerificationResult object
        """
        # Extract evidence texts
        evidence_texts = self._extract_evidence_texts(answer.full_text)

        if not evidence_texts:
            return VerificationResult(
                is_verified=False,
                total_evidences=0,
                verified_evidences=0,
                failed_evidences=[],
                char_match_rate=0.0
            )

        # Verify each evidence
        verified_count = 0
        failed_evidences = []
        total_chars = 0
        matched_chars = 0

        for i, evidence in enumerate(evidence_texts):
            is_found = False
            source_fact = None

            # Check if evidence is in any supporting fact
            for j, fact in enumerate(supporting_facts):
                if evidence in fact.text:
                    is_found = True
                    source_fact = fact
                    # Count matched characters
                    total_chars += len(evidence)
                    matched_chars += len(evidence)
                    break

            if is_found:
                verified_count += 1
            else:
                failed_evidences.append({
                    "evidence_index": i,
                    "evidence_text": evidence[:100] + "..." if len(evidence) > 100 else evidence,
                    "reason": "Not found in supporting facts"
                })

        # Calculate verification metrics
        char_match_rate = (matched_chars / total_chars) if total_chars > 0 else 0.0

        is_verified = (
            verified_count == len(evidence_texts) and
            char_match_rate >= 0.95
        )

        return VerificationResult(
            is_verified=is_verified,
            total_evidences=len(evidence_texts),
            verified_evidences=verified_count,
            failed_evidences=failed_evidences,
            char_match_rate=char_match_rate
        )

    def _extract_evidence_texts(self, text: str) -> List[str]:
        """Extract all <|EVIDENCE|>...</|EVIDENCE|> spans from text"""
        # Match <|EVIDENCE|>text</|EVIDENCE|>
        # Pattern: <|?EVIDENCE|?>(.*?)</|?EVIDENCE|?>
        # \|? matches optional escaped pipe, then literal text
        pattern = r'<\|?EVIDENCE\|?>(.*?)</\|?EVIDENCE\|?>'
        matches = re.findall(pattern, text, re.DOTALL)
        return [m.strip() for m in matches]

    def _extract_evidence_spans(
        self,
        answer: SyntheticAnswer,
        supporting_facts: List[SupportingFact]
    ) -> List[EvidenceSpan]:
        """Extract evidence spans with source information"""
        evidence_texts = self._extract_evidence_texts(answer.full_text)
        spans = []

        for i, evidence in enumerate(evidence_texts):
            # Find source
            for j, fact in enumerate(supporting_facts):
                if evidence in fact.text:
                    # Find character positions
                    char_start = fact.text.find(evidence)
                    char_end = char_start + len(evidence)

                    span = EvidenceSpan(
                        text=evidence,
                        source_fact_index=j,
                        source_pmcid=fact.pmcid,
                        source_sid=fact.sid,
                        char_start=char_start,
                        char_end=char_end
                    )
                    spans.append(span)
                    break

        return spans

    def validate_format(self, answer: SyntheticAnswer) -> Tuple[bool, List[str]]:
        """
        Validate answer format

        Checks:
        1. Has <|think|> tags
        2. Has <|answer|> tags
        3. Has at least one <|EVIDENCE|> tag
        4. Final answer is concise

        Returns:
            (is_valid, list of issues)
        """
        issues = []

        # Check think tags
        if "<|think|>" not in answer.reasoning:
            issues.append("Missing <|think|> tag")

        if "</|think|>" not in answer.reasoning:
            issues.append("Missing </|think|> tag")

        # Check answer tags
        if "<|answer|>" not in answer.final_answer:
            issues.append("Missing <|answer|> tag")

        if "</|answer|>" not in answer.final_answer:
            issues.append("Missing </|answer|> tag")

        # Check evidence tags
        if "<|EVIDENCE|>" not in answer.full_text:
            issues.append("No <|EVIDENCE|> tags found")

        # Check final answer length
        answer_text = answer.final_answer.replace("<|answer|>", "").replace("</|answer|>", "").strip()
        if len(answer_text) > 500:
            issues.append("Final answer too long (should be concise)")

        return len(issues) == 0, issues

    def export_answer(
        self,
        answer: SyntheticAnswer,
        output_path: str
    ) -> None:
        """Export answer to JSON"""
        import json
        from pathlib import Path

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "question": answer.question,
            "reasoning": answer.reasoning,
            "final_answer": answer.final_answer,
            "evidence_copy_verified": answer.evidence_copy_verified,
            "verification_details": answer.verification_details,
            "evidence_spans": [
                {
                    "text": span.text,
                    "source_pmcid": span.source_pmcid,
                    "source_sid": span.source_sid,
                    "char_start": span.char_start,
                    "char_end": span.char_end
                }
                for span in answer.evidence_spans
            ],
            "supporting_facts": answer.supporting_facts
        }

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"✓ Answer exported to {output_path}")


if __name__ == "__main__":
    # Test the answer generator
    from src.agents.fact_extractor import SupportingFact

    # Sample supporting facts
    facts = [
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

    question = "How do BRCA1 and TP53 differ in their roles in breast cancer?"

    # Generate answer
    print("✍️  Generating answer...")
    generator = AnswerGenerator()

    answer = generator.generate_answer(
        question=question,
        supporting_facts=facts,
        verify_evidence=True
    )

    print(f"\n{'='*60}")
    print("Generated Answer:")
    print('='*60)
    print(answer.full_text)

    print(f"\n{'='*60}")
    print("Verification:")
    print('='*60)
    print(f"  Evidence copy verified: {answer.evidence_copy_verified}")
    print(f"  Verification details: {answer.verification_details}")

    # Validate format
    is_valid, issues = generator.validate_format(answer)
    print(f"\n  Format valid: {is_valid}")
    if issues:
        print(f"  Issues: {issues}")

    # Export
    generator.export_answer(answer, "data/interim/test_answer.json")
