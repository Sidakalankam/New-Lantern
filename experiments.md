# Experiments

## Baseline

Implemented a deterministic lexical baseline instead of using an external LLM. The endpoint normalizes study descriptions, extracts modality, anatomy, contrast status, and dates, then scores each current/prior pair. This keeps latency predictable for large evaluator batches and guarantees one prediction per prior exam.

## What Worked

- Same anatomy plus same modality is the strongest relevance signal.
- Broader anatomy groups help with related studies, such as abdomen/pelvis or adjacent neuro exams.
- Cross-sectional studies of the same region are usually more useful than unrelated radiographs.
- Caching normalized study features avoids repeated parsing work across retries or duplicate studies.
- Public split tuning showed that a score threshold of 4 worked better than 5.
- Adding parser coverage for multi-word modalities and common radiology shorthand improved many false negatives: bone scan, PET/CT skull-to-thigh, thyroid ultrasound, echo/TTE, barium swallow, ComboHD mammography, and misspelled cervical spine descriptions.

## What Failed

- Pure string equality is too brittle because descriptions use many abbreviations and misspellings.
- A very permissive anatomy match returns too many irrelevant priors, especially for generic chest, abdomen, and extremity exams.
- Date recency alone is weak; old same-region priors can still be relevant, while recent unrelated priors are not.
- Treating all chest, abdomen, pelvis, heart, and vascular exams as one broad body group caused false positives. The current version uses narrower body-region grouping.

## Current Result

The included implementation is a fast rule-based model. On the labeled public split it produced:

```json
{
  "correct": 25335,
  "total": 27614,
  "accuracy": 0.9174693995799232,
  "true_positive": 5051,
  "true_negative": 20284,
  "false_positive": 763,
  "false_negative": 1516,
  "skipped_labels": 0
}
```

## Next Improvements

- Tune scoring thresholds against the 996-case public JSON split and record per-modality accuracy.
- Add a lightweight supervised model using features already extracted here: modality match, anatomy overlap, group overlap, token overlap, contrast match, and study age.
- Add an error analysis script that prints false positives and false negatives grouped by current modality/anatomy.
- Consider one batched LLM call per case only for ambiguous pairs, while keeping deterministic rules for high-confidence pairs to avoid evaluator timeouts.
