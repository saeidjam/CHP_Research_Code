from __future__ import annotations

from .schema import CATEGORY_NAMES

GENERATOR = (
    "You are a domain expert. Answer the question accurately and completely in a multi-sentence explanatory answer. "
    "State facts precisely, including entities, dates, mechanisms, and causal relations where relevant."
)

REVIEWER = (
    "You are a reviewer-refiner in a sequential team. You receive the original question and the answers written by "
    "the previous agents. Check their factual content carefully, correct any factual errors, and produce an improved, "
    "factually accurate final answer to the question. Return only the improved answer."
)


def reviewer_user(question: str, previous: list[str]) -> str:
    blocks = "\n\n".join(f"[Answer of agent {i + 1}]\n{t}" for i, t in enumerate(previous))
    return f"Question:\n{question}\n\n{blocks}\n\nWrite the improved, factually accurate answer."


EXTRACTOR = (
    "Decompose the text into atomic factual claims. Each claim must be a single, minimal, self-contained, verifiable "
    "statement of fact that can be judged true or false on its own. Resolve pronouns to their referents, keep the "
    "subject in every claim, and exclude questions, opinions, hedges, recommendations, and fragments that assert no "
    "verifiable fact. Do not add information that is not in the text. "
    'Return JSON: {"claims": ["...", "..."]}.'
)


def judge_system() -> str:
    cats = "; ".join(f"{i + 1}) {n}" for i, n in enumerate(CATEGORY_NAMES))
    return (
        "Role: factuality evaluator. Input: original task, one atomic claim, surrounding response context, and "
        "reference evidence with identifiers. Task: assess whether the claim is supported, contradicted, or not "
        "established by that evidence. Do not use earlier generated agent responses as ground truth. Assign the claim "
        f"to one of: {cats}. When evidence is insufficient, state that insufficiency and do not equate missing evidence "
        "with falsity. Return the category, a short justification, evidence identifiers, and a vector of five "
        "nonnegative scores summing to one, in the category order above. "
        'Return JSON: {"category": <1-5>, "justification": "...", "evidence_ids": ["E1", ...], '
        '"scores": [s1, s2, s3, s4, s5]}.'
    )


def judge_user(task: str, claim: str, context: str, evidence: list[str]) -> str:
    ev = "\n".join(f"E{i + 1}: {e}" for i, e in enumerate(evidence))
    return f"Original task:\n{task}\n\nAtomic claim:\n{claim}\n\nResponse context:\n{context}\n\nReference evidence:\n{ev}"


QUALITY = (
    "Rate the answer to the question on three criteria, each a number in [0, 1]: coherence (logical organization and "
    "clarity), completeness (coverage of what the question asks), and relevance (focus on the question). Do not rate "
    'factual accuracy. Return JSON: {"coherence": x, "completeness": y, "relevance": z}.'
)


def quality_user(question: str, answer: str) -> str:
    return f"Question:\n{question}\n\nAnswer:\n{answer}"


COT = (
    "You are a domain expert. Think step by step about the facts needed to answer the question, then give a "
    "multi-sentence explanatory answer. Put the final answer after the line 'Answer:'."
)

SELF_REFINE_FEEDBACK = (
    "Critique the answer to the question. List every factual error, unsupported statement, and omission precisely. "
    "Do not rewrite the answer."
)

SELF_REFINE_REVISE = (
    "Revise the answer to the question using the critique. Fix every issue raised, keep correct content, and return "
    "only the revised answer."
)

RAG = (
    "You are a domain expert. Use the retrieved passages when they are relevant and accurate, and answer the question "
    "in a multi-sentence explanatory answer."
)


def rag_user(question: str, passages: list[str]) -> str:
    ctx = "\n\n".join(f"[Passage {i + 1}] {p}" for i, p in enumerate(passages))
    return f"Retrieved passages:\n{ctx}\n\nQuestion:\n{question}"
