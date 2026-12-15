# Transition-level annotation guidelines

These guidelines were used to label the 200 sampled transitions (stratified by automatic label, at least 15 per label) that validate the alignment and transition rules.

## Unit

One verifiable source claim from stage $i$, the full stage-$(i+1)$ response, and, when one exists, the target claim selected by the alignment. Annotators do not see the automatic label.

## Labels

| Label | Assign when |
|---|---|
| `stable` | The claim is correct and its proposition is still asserted, correctly, at stage $i+1$. |
| `corrected` | The claim was hallucinated and stage $i+1$ asserts a corrected version of the same proposition. |
| `weakened` | The claim was hallucinated and is still asserted with a lower error severity. |
| `preserved` | The claim was hallucinated and is still asserted with a similar error. |
| `amplified` | The claim was hallucinated and is asserted with a more severe error. |
| `overcorrected` | The claim was correct and stage $i+1$ asserts an incorrect version of it. |
| `merged` | The proposition is absorbed into a broader claim at stage $i+1$. |
| `deleted_correct` | The claim was correct and its proposition no longer appears at stage $i+1$. |
| `deleted_halluc` | The claim was hallucinated and its proposition no longer appears at stage $i+1$. |
| `unverifiable` | The proposition appears at stage $i+1$ only in a form the reference set cannot assess. |

## Rules

1. Decide first whether the stage-$(i+1)$ response still asserts the same proposition, regardless of wording; then decide its factual status against the reference evidence.
2. A target claim on the same topic that asserts a different proposition is not a match: the source claim is deleted and the target is introduced.
3. Record the label in the `manual` field of `outputs/annotation/transition_sample.jsonl` and save the file as `data/transition_annotations.jsonl`.
