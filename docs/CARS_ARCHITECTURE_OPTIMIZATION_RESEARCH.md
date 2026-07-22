# CARS Architecture Optimization Research Notes

## Status

- Branch: `codex/cars-architecture-optimization`
- Baseline commit: `3f477f7`
- Scope: architecture analysis only; no CARS search behavior has been changed yet.
- Baseline CQ50 result: CARS mean final-audit score 9.510 versus EQPR 8.595,
  but CARS used 4,000,092 generation/search tokens and 1,362 calls versus
  EQPR's 1,396,718 tokens and 509 calls.

## 1. Search-time `abstain` verification

### Current behavior

For every root or generated child, the local verifier returns one of three
routes:

1. deterministic `fail`: authoritative failure, no LLM fallback;
2. deterministic `pass`: no LLM fallback;
3. hard-verifiable `abstain`: two LLM calls, first a blind solve and then an
   answer/rationale/formal-representation cross-check.

After that, the same candidate is evaluated again by Setwise together with the
global incumbent and the other newly generated children. Setwise sees the full
question, answer, rationale, formal representation, and verification evidence.

In CQ50, 270 of 323 tree nodes used the two-call LLM fallback, while only 42
were deterministic passes and 11 deterministic failures. The fallback is
therefore a major source of repeated evaluation.

### Proposed change

At search time:

- deterministic `fail` remains authoritative;
- deterministic `pass` remains positive local evidence;
- deterministic `abstain` remains explicitly `unknown`, with no independent
  LLM call;
- Setwise judges overall candidate quality and relative preference using the
  item plus the local `pass/fail/abstain` evidence;
- the frozen independent final auditor remains responsible for method-level
  independent quality evaluation.

This change removes the claim that CARS performs independent LLM verification
at every search node. Setwise is a relative search critic, not a blind verifier,
because it sees declared answers and rationales. The tradeoff is acceptable if
the goal is efficient search rather than an independent correctness certificate
for every intermediate node.

### Required safeguards

- Setwise must never override a deterministic `fail`.
- An `abstain` candidate must not receive a positive deterministic reward; its
  local reward contribution is zero.
- Setwise must explicitly inspect mathematical correctness, answer uniqueness,
  answer/rationale consistency, target alignment, and distractor validity.
- Final evaluation stays blind and independent from the search trace.

## 2. Patch semantics

### Current implementation

`diagnose()` maps failed finding codes to typed patch requests. Examples:

| Failure | Patch | Mutable fields |
|---|---|---|
| `unique_answer` | `rebuild_distractors` | options, answer, rationale |
| `answer_consistency` | `align_answer` | options, answer, rationale, formal representation |
| target knowledge | `content_alignment` | stem, options, answer, rationale, formal representation |
| context/fairness | `context_fairness` | stem, rationale |

The patch model receives the complete contract, current item, failed findings,
already satisfied findings, allowed fields, and protected fields. It returns
only `{"changes": {...}}`. The code applies these changes to a deep copy and
rejects edits outside the allowed field set.

The weakness is scheduling: a newly generated failing child is currently added
to Setwise and the MCTS tree. It is patched only if PUCT selects that failing
node in a later iteration. Thus a known-bad state can participate in ranking,
consume a tree slot, and provide context for later reflection.

### Proposed repair-on-detection transition

For every newly generated candidate:

1. run the deterministic verifier;
2. if no deterministic failure, admit it to the candidate pool;
3. if failures exist, construct an atomic typed patch transaction over all
   interacting failed fields;
4. apply the patch directly to that candidate before it becomes a tree node;
5. rerun deterministic verification;
6. admit only the repaired version if its target failures are removed and no
   protected invariant is damaged;
7. otherwise discard the branch or retain the failed draft only as diagnostic
   trace, never as an expandable search state.

The original failing draft and its findings should be stored in the edge trace
for reproducibility, but subsequent prompts should receive the repaired state,
not the erroneous item text.

### Atomicity requirement

When failures interact, separate one-field patches are unsafe. For example,
answer inconsistency may require coordinated edits to options, answer,
rationale, and formal representation. The repair operation should therefore
combine compatible failed codes into one transaction and validate the entire
post-patch item before tree admission.

## 3. Transferable techniques from other LLM systems

### A. Tool-grounded repair instead of unconstrained self-correction

CRITIC validates outputs with external tools and then revises them using the
resulting feedback. Self-Debugging similarly reuses concrete execution/error
feedback and reports substantially better sample efficiency than generating
many independent candidates. These results support CARS's deterministic
failure-to-typed-patch path and the proposed immediate repair transition.

- CRITIC: https://arxiv.org/abs/2305.11738
- Teaching Large Language Models to Self-Debug: https://arxiv.org/abs/2304.05128

Applicable trick: treat deterministic findings as executable repair contracts,
not merely as reward penalties or text appended to the next reflection.

### B. Search over short actions before materializing full candidates

Tree of Thoughts searches over coherent intermediate thoughts rather than
always generating complete final outputs. RAP incrementally expands reasoning
states with task-specific rewards. Both suggest separating a short search
action from the expensive full question realization.

- Tree of Thoughts: https://arxiv.org/abs/2305.10601
- RAP: https://arxiv.org/abs/2305.14992

Applicable trick: first propose compact, distinct revision actions; remove
duplicate or dominated actions locally; instantiate a full question only for
selected actions. This attacks the observed `no_novel_children` waste before
full generation tokens are spent.

### C. Keep failure memory separate from the active state

Reflexion stores verbal feedback in episodic memory so later trials can avoid
past mistakes. LATS combines reflection, environment feedback, and tree search.
For CARS, the transferable part is not to keep a known-wrong question as an
active node, but to keep a compact failure signature outside the searchable
item state.

- Reflexion: https://papers.nips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html
- LATS: https://arxiv.org/abs/2310.04406

Applicable trick: maintain per-path memory such as `failure code + attempted
patch + outcome`, and use it to suppress repeated faulty actions without
feeding the complete erroneous item into later prompts.

### D. Allocate test-time compute by uncertainty and difficulty

Compute-optimal test-time scaling finds that the best strategy depends on the
problem and can be more than four times as efficient than uniform best-of-N.
This supports dynamic branch width and selective evaluator repetition.

- Scaling LLM Test-Time Compute Optimally: https://arxiv.org/abs/2408.03314

Applicable trick: one branch and one Setwise judgment for clear/easy states;
additional branches or swapped-order re-evaluation only when the incumbent and
challenger are close or the judge is uncertain.

### E. Use distinguishing checks only for close candidates

S* adaptively generates distinguishing tests for pairwise candidate selection,
while PAIRS uses uncertainty-guided local pairwise comparisons to build a
global ranking efficiently.

- S*: https://arxiv.org/abs/2502.14382
- PAIRS: https://arxiv.org/abs/2403.16950

Applicable trick: replace fixed two-or-three full Setwise rankings with one
initial incumbent-versus-challenger judgment. If confidence is low or evidence
conflicts, request a targeted second judgment focused only on the dimensions
that distinguish the two candidates.

### F. Preserve order-bias protection, but make it adaptive

LLM listwise and pairwise judges are sensitive to candidate position. The
current opaque IDs and randomized ordering are therefore justified. However,
position swapping need not be paid for on every clear comparison.

- Pairwise ranking and position-bias analysis:
  https://aclanthology.org/2024.findings-naacl.97.pdf

Applicable trick: retain randomized first order, sample periodic swapped-order
audits for calibration, and trigger an immediate swap only for low-confidence
or near-tie decisions.

## 4. Recommended CARS vNext architecture

1. Generate a root candidate and run deterministic verification.
2. If root fails, repair it immediately and reverify before root admission.
3. PUCT selects a valid or unresolved (`abstain`) node; known failures are never
   selectable.
4. Generate short, distinct improvement actions.
5. Instantiate one candidate by default; expand more only under uncertainty.
6. Deterministically verify each draft.
7. Immediately patch deterministic failures; discard unrepaired drafts.
8. Run one Setwise comparison between incumbent and admissible challengers.
9. Repeat or request a targeted distinguishing comparison only when uncertain.
10. Backpropagate relative quality plus deterministic evidence; `abstain`
    contributes zero local evidence rather than an extra LLM verification score.
11. Stop when the incumbent remains preferred and no actionable defect or novel
    improvement direction remains.

## 5. Proposed ablations before accepting the architecture

| Ablation | Purpose |
|---|---|
| Remove search-time LLM fallback only | Measure duplicate-verification savings and quality impact |
| Immediate repair before tree admission | Test hard-error containment and patch success rate |
| Adaptive Setwise repeat | Measure judge calls saved versus ranking stability |
| Action-first expansion | Measure duplicate candidates and full-generation calls avoided |
| Full vNext | Measure final score, win rate, tokens, calls, and latency against frozen EQPR/CARS baselines |

Primary acceptance criterion: preserve the frozen CARS final-audit quality and
hard-error performance while materially reducing calls and tokens. Search-time
deterministic pass rate is a routing diagnostic, not an optimization target.
