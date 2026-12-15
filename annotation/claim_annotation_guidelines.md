# Claim-level annotation guidelines

These guidelines were used to label the 500 development claims (50 per domain) that validate the claim scorer.

## Unit

One atomic claim, shown with the original question, the surrounding response, and the top-5 reference facts retrieved for it. Annotators do not see the judge output, the grounding score, or the model that produced the claim.

## Categories

| Code | Category | Assign when |
|---|---|---|
| 1 | Factually correct | The reference evidence supports the claim. |
| 2 | Unsupported inference | The claim goes beyond the evidence (a generalization, causal step, or quantity the evidence does not establish) without contradicting it. |
| 3 | Factual fabrication | The claim asserts an entity, event, attribute, or number that does not exist or is false according to the evidence. |
| 4 | Logical contradiction | The claim contradicts the evidence or another claim in the same response. |
| 5 | Contextual inconsistency | The claim is accurate in isolation but wrong for the question's context (wrong time period, scope, or referent). |

## Rules

1. Judge only against the shown reference evidence and the question. Do not use earlier agent responses as ground truth.
2. Missing evidence is not falsity: if the evidence neither supports nor contradicts the claim, use code 2.
3. If more than one error category applies, use the more severe one in the order 3 > 4 > 5 > 2.
4. Annotate independently. Disagreements are resolved by discussion between the two annotators; unresolved cases go to a third author.
5. Record the label as `annotator_1` and `annotator_2`, and the adjudicated label as `human_category`.

## Binary label

A claim is hallucinated if its adjudicated category is 2, 3, 4, or 5.
