"""
techniques/prompts.py
=====================
Prompt Engineering Templates

Three prompting strategies
───────────────────────────
  zero_shot  — role + instruction + context + question
  few_shot   — k in-context (context, question, answer) exemplars
  cot        — chain-of-thought with explicit reasoning steps

Design principles
──────────────────
  1. Clear role:   "You are an expert research analyst."
  2. Output spec:  "Be concise (1–3 sentences)."
  3. Delimiters:   ### markers prevent context bleeding.
  4. Pos + neg:    few-shot bank includes both classes.
  5. Length hint:  prevents rambling generation.
"""

from typing import Dict, List


class PromptBuilder:
    """
    Factory for all prompt strings used across the four pipeline tasks.
    Import and instantiate once in each model module.
    """

    # ── Task 4: QA — Zero-shot ────────────────────────────────
    def zero_shot_qa(self, question: str, context: str) -> str:
        return (
            "You are an expert research analyst.\n"
            "Answer the question using ONLY the information in the context.\n"
            "Be concise (1–3 sentences). If not found, say 'Not found.'\n\n"
            f"### Context\n{context.strip()}\n\n"
            f"### Question\n{question.strip()}\n\n"
            "### Answer\n"
        )

    # ── Task 4: QA — Few-shot ─────────────────────────────────
    def few_shot_qa(
        self,
        question:  str,
        context:   str,
        exemplars: List[Dict],
    ) -> str:
        prompt = (
            "You are an expert research analyst.\n"
            "Read each example, then answer the final question concisely.\n\n"
        )
        for ex in exemplars:
            prompt += (
                f"### Example Context\n{ex['context']}\n"
                f"### Example Question\n{ex['question']}\n"
                f"### Example Answer\n{ex['answer']}\n\n"
            )
        prompt += (
            f"### Context\n{context.strip()}\n"
            f"### Question\n{question.strip()}\n"
            "### Answer\n"
        )
        return prompt

    # ── Task 4: QA — Chain-of-Thought ────────────────────────
    def cot_qa(self, question: str, context: str) -> str:
        return (
            "You are an expert research analyst. Think step-by-step.\n\n"
            f"### Context\n{context.strip()}\n\n"
            f"### Question\n{question.strip()}\n\n"
            "### Reasoning\nLet's think step by step:\n"
            "1. What does the context say about this topic?\n"
            "2. Which part is most relevant to the question?\n"
            "3. What is the direct, concise answer?\n\n"
            "### Final Answer\n"
        )

    # ── Task 2: Claim validation — Few-shot ───────────────────
    def few_shot_claim(
        self,
        sentence:  str,
        exemplars: List[Dict],
    ) -> str:
        prompt = (
            "You are a scientific text analyst.\n"
            "Determine if the sentence below is an INNOVATION CLAIM "
            "(proposes a novel idea, first-ever achievement, or "
            "measurable improvement).\n"
            "Respond with exactly: YES or NO.\n\n"
        )
        for ex in exemplars:
            label = "YES" if ex["is_claim"] else "NO"
            prompt += (
                f'Sentence: "{ex["sentence"]}"\n'
                f'Innovation claim: {label}\n\n'
            )
        prompt += f'Sentence: "{sentence}"\nInnovation claim:'
        return prompt

    # ── Task 1: Classification — Zero-shot ───────────────────
    def zero_shot_classify(self, text: str) -> str:
        return (
            "Classify the research text into exactly ONE of these categories:\n"
            "abstract | introduction | methodology | experiments | "
            "results | discussion | conclusion\n\n"
            f'Text: "{text[:300]}"\n\nCategory:'
        )

    # ── Task 3: Summarisation ────────────────────────────────
    def summarize(self, text: str) -> str:
        return (
            "Summarise the following research text in 2–3 sentences, "
            "highlighting the main contribution and key results:\n\n"
            f"{text}\n\nSummary:"
        )

    # ── Dispatch helper ───────────────────────────────────────
    def build_qa_prompt(
        self,
        question:  str,
        context:   str,
        mode:      str,
        exemplars: List[Dict],
    ) -> str:
        """
        Dispatch to the right prompt template based on mode string.
        mode: "zero_shot" | "few_shot" | "cot"
        """
        if mode == "few_shot":
            return self.few_shot_qa(question, context,
                                    exemplars[:3])
        elif mode == "cot":
            return self.cot_qa(question, context)
        else:
            return self.zero_shot_qa(question, context)
