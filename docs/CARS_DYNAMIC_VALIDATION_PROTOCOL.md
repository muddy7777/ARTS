# CARS dynamic-search validation protocol

## Locked model roles

- Generation and reflection: `qwen3.5-122b-a10b`, thinking disabled.
- Blind second parse and independent fallback: `qwen3.7-plus-2026-05-26`,
  thinking disabled.
- Final blind multidimensional audit: `qwen3.7-plus-2026-05-26`, thinking
  disabled.

The verification and final-audit models are isolated from the generation model,
but they are still from the same Qwen family. Reports must not describe this as
cross-family validation.

## What “independent fallback” means

The local verifier runs first. If it produces an explicit deterministic
failure, that result remains authoritative and may trigger a typed Patch. If
the local solver cannot verify unique-answer or answer consistency, it returns
`abstain` and the following two-call fallback is used:

1. Blind second parse: the model sees only the natural-language question and
   options. It does not see the target, declared answer, rationale, or generator
   formal representation. It independently derives an answer and a formal
   relation.
2. Cross-check: a second call compares that frozen parse with the declared
   answer, rationale, and generator formal representation. Its
   `pass/fail/abstain` result is soft evidence with a confidence value.

An LLM pass never replaces an available deterministic failure.

## Search-time setwise protocol

- Every candidate includes the full joint state: design thought, question,
  options, answer, rationale, formal representation, and layered verification
  evidence.
- Each setwise call receives freshly generated opaque IDs. Anchor and child
  roles are not encoded in the IDs.
- Two independently shuffled rankings are collected. If their winners differ,
  a third ranking is requested.
- Feedback is candidate-specific: defects, improvement direction, and
  confidence are mapped back to the correct tree node.
- A low-agreement comparison cannot trigger the no-gain early stop.

## Dynamic stopping

`iterations` is a safety ceiling, not a target number of completed iterations.
CARS dynamically selects an expandable node with PUCT and stops when one of the
following occurs:

1. two consecutive high-agreement expansions fail to improve the incumbent by
   `min_utility_gain`;
2. the tree contains no expandable node below the depth safety ceiling;
3. no novel child can be produced;
4. the safety iteration ceiling is reached.

Total-token, call-count, and accumulated-latency budgets are not hard stopping
conditions in the current CARS pilot. They are still logged for post-hoc
quality-cost analysis. EQPR retains its fixed iteration/depth protocol.

## Evaluator validation gate

The evaluator must be validated before method comparison on a frozen set that
contains:

- correct parent-to-child repairs;
- surface rewrites with no real improvement;
- changes that repair one dimension but damage another;
- explicit and subtle mathematical errors;
- incomplete or truncated rationales;
- target-alignment failures;
- equivalent distractors and multiple-correct-answer cases.

Report at least:

1. hard-error detection rate and false-accept rate;
2. parent-child preference accuracy;
3. randomized-order agreement and swapped-order consistency;
4. Spearman/Kendall agreement with blinded human ratings;
5. per-dimension score distribution and ceiling rate;
6. calibration by confidence band;
7. token and call cost, including retries.

The final audit uses seven 0–4 dimensions. The scalar 0–10 score is computed in
code from frozen weights. A mathematical hard error is capped at 4/10, and an
item with incomplete rationale cannot be automatically accepted even if its
weighted total is high.
