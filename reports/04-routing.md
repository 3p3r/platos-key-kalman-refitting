# PoC 4 · Does choosing among translations justify a particle filter?

[Study design](../docs/04-routing.md) · [Split audit](evidence/splits.json) · [Candidate maps](../pk/bank.py)

## Eligibility of the map bank

A specialist needs 128 distinct fit subjects with the same relation. These counts use only one prespecified representative question per subject. The columns below count available fit questions, independent of whether either model gets them right.

| Fit prefix | Director | Screenwriter | Genre | Author | Eligible specialists, capped at four |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 40 | 29 | 25 | 25 | 0 |
| 1,024 | 129 | 119 | 109 | 115 | 1 |
| 1,536 | 189 | 185 | 150 | 168 | 4 |
| 4,096 | 488 | 477 | 436 | 428 | 4 |

The last column caps the bank at four. The small local pilot cannot support the required pair of specialists. The full fit manifest has enough subjects for four. The upper bound must therefore be measured on a larger eligible fit pool before interpreting routing.

The deployable choices would be four relation maps plus the rank-32 global map. Every oracle gets the native answer and three global maps (rank 32, rank 128 and full width). The specialist oracle also gets four relation maps. Each of five random oracles adds four partition-matched maps to the same global options. The oracle may inspect the correct answer and is only a bound on choosing one response. It cannot serve as a deployable result.

## Decision on 512 development subjects

**Stop before routing.** Even choosing the correct answer whenever any candidate produced it covered 76/512 (14.84%). The strongest fixed score was 64/512 (12.50%). The oracle gained 2.34 percentage points [0.98, 3.13], below the required 5 pp. The specialists also missed the requirement to exceed the stronger comparison oracle by 2 pp. The observed difference was −0.16 pp [−0.47, 0.00]. Intervals use 10,000 paired subject draws. The oracle is privileged and these are development comparisons.

All methods used the direct question on every subject. The rank-32 specialists were estimated in shared bases on the 4,096 fit groups. Each received only the fit rows for its property for fitting its own center, scale and rotation. Teacher block 11 and student block 5 were fixed by PoC 1.

| Fixed output | Correct / 512 | Accuracy | Rescued / 448 | Broken / 64 |
| --- | ---: | ---: | ---: | ---: |
| Native | 64 | 12.50% | 0 | 0 |
| Global, rank 32 | 46 | 8.98% | 3 | 21 |
| Global, rank 128 | 60 | 11.72% | 6 | 10 |
| Global, full width | 64 | 12.50% | 8 | 8 |
| Director | 48 | 9.38% | 4 | 20 |
| Screenwriter | 49 | 9.57% | 3 | 18 |
| Genre | 48 | 9.38% | 3 | 19 |
| Author | 46 | 8.98% | 3 | 21 |

| Choice given the answer | Correct / 512 | Accuracy |
| --- | ---: | ---: |
| Native or a global configuration | 75 | 14.65% |
| Above plus the four specialists | 76 | 14.84% |
| Above global options plus four random maps, five banks | 77, 77, 77, 76, 77 | Mean 15.00% |

The one added answer was John Grisham for *The Partner* (row 6412151). Both the genre and author specialists found it. So did at least one map in every random bank. Against native, the specialized oracle had 12 wins, no losses and 500 ties. Against the per-question random-bank average, it had no wins, one loss and 511 ties.

As an audit we also recomputed the bound using just native and the rank-32 global map as common options. These covered 67/512. Adding specialists reached 69/512. The five random banks reached 70, 69, 69, 68 and 69. This narrower bank also fails both cutoffs.

Producing the bank predictions used 6,486 forward calls, 2,648,617 student tokens including batch padding and fallback work, 96.7 s of scoring and 999 MiB peak device allocation. Costs exclude anchor collection and fitting. [Saved metrics](evidence/deezx/metrics.json) and [predictions](evidence/deezx/predictions.parquet) include all 20 random specialists.

The oracle failed both Stage A thresholds. Prefix scores, exact routing overhead, particle collapse and particle latency are therefore unmeasured. The dedicated 1,019 routing-test subjects stayed sealed. This rules out investing in a particle approximation for this small fixed bank under the protocol. It leaves mixtures, learned representations and tracking a genuinely changing context open.
