# Falsification log

Frozen before any real data. Never edited after results, except to add dated entries at the bottom.

## Margins (smallest effects of interest)
- Listener and machine CER: 5 points. Anchor: about one misheard word in a 20-word sentence, the point where a facilitator re-reads. CHECK, then freeze.
- Mean opinion score: 0.5. Anchor: half an absolute-category step. CHECK, then freeze.
- INT8 rule: INT8 ships only if validation machine CER stays within +2 points of FP32 (TOST, 90% interval).

## Primary test
Listener CER, main model (MAIN_school140) against the matched comparator (L5_matched), school side.
Paired Wilcoxon on per-sentence means, two-way (listener, sentence) bootstrap 95% interval, TOST at +-5.

## Test families (Holm within each)
- A: MOS, main vs L2, L4, L5, L6 Simba, L6 nano-twi (5 tests)
- B: listener CER, main vs L5 and L2, plus the domain loss (3 tests)
- C (supporting): machine CER, main vs every rung (8 tests)

## Pre-committed outcomes
| Outcome | Condition | Claim | Title |
|---|---|---|---|
| Gain | 95% interval of (main minus L5) entirely below 0 | 140 school sentences recover a stated share of the domain loss, speaker held constant | A Small School Set Recovers Most of the Scripture-to-School Loss in an Asante Twi Voice |
| Equivalence | 90% interval inside +-5 | The loss is speaker and voice, not text domain | Speaker, Not Scripture: What Limits Asante Twi Voices on School Text |
| Inconclusive | Neither | Bounds reported, no claim of no difference | How Much Local Speech Does an Offline Asante Twi Reader Need? |
| Worse | 95% interval entirely above 0 | 140 school sentences are too few for this base voice | When Local Adaptation Hurts: Asante Twi Voices on School Text |

## Forbidden after results
Re-running seeds or splits until the verdict moves. Changing the metric, threshold, test, family or margin.
Dropping a rung where the main model loses. Re-tuning the main model. Writing "no difference" for an inconclusive result.

## Dated entries (failed attempts, surprises, decisions)
- YYYY-MM-DD: (first entry)
