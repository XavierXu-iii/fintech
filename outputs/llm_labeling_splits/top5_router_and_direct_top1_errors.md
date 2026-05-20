# Top5 Router and Direct Top1 Error Analysis

Evaluation set: `silver_labeled_test_gold.csv`, 3,081 HS-code-derived silver-label rows.

## What changes when Top3 becomes Top5

The model probabilities did not change. The same ensemble was rerun with five serialized candidates instead of three.

| Scope | Top1 | Top2 | Top3 | Top4 | Top5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| all test rows | 85.30% | 92.24% | 95.07% | 96.46% | 97.50% |

Top5 adds 2.43 percentage points over Top3 on the full silver-label test set.

## Same routes, more candidates

If the routing decision stays unchanged and only the candidate list grows from 3 to 5:

| Router | Route | Rows | Top1 | Top3 | Top5 |
| --- | --- | ---: | ---: | ---: | ---: |
| guarded | `direct_top1` | 1,935 | 97.31% | 99.48% | 99.79% |
| guarded | `topk_assist` | 766 | 75.98% | 93.99% | 97.26% |
| guarded | `manual_review` | 380 | 42.89% | 74.74% | 86.32% |
| refined targeted | `direct_top1` | 1,701 | 98.12% | 99.59% | 99.76% |
| refined targeted | `topk_assist` | 885 | 81.69% | 96.61% | 98.42% |
| refined targeted | `manual_review` | 495 | 47.68% | 76.77% | 88.08% |

Top5 is most useful in `topk_assist`: under the recommended targeted router, misses fall from 30 rows at Top3 to 14 rows at Top5.

## Top5-specific routing implication

The earlier targeted router moved some Top3-weak slices to `manual_review`. If the UI really shows Top5, those demotions are less necessary.

| Router | Direct rows | Direct Top1 | Assist rows | Assist Top3 | Assist Top5 | Manual rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| refined targeted Top5 | 1,701 | 98.12% | 885 | 96.61% | 98.42% | 495 |
| refined balanced Top5 | 1,701 | 98.12% | 987 | 95.44% | 97.87% | 393 |

If Top5 is acceptable to the reviewer, `refined balanced Top5` is the better operating point: it keeps the same auto-accept quality, restores 102 rows from manual review to assisted review, and still gives the assisted pool a 97.87% Top5 hit rate.

A more aggressive scenario that moves manual `植物产品`、`贱金属`、`塑料橡胶` predictions back to Top5 assistance would reduce manual review to 290 rows, but the assisted Top5 hit rate drops to 97.06% and Top3 hit rate drops to 92.84%. That is probably too aggressive unless reviewers are comfortable scanning five labels.

## What is still wrong in direct Top1

Using the refined targeted Top5 output, `direct_top1` has 1,701 rows and 32 Top1 errors. Among these 32 errors:

- 25 have the silver label inside Top3.
- 28 have the silver label inside Top5.
- 4 are still missed even by Top5.

### Error concentration by predicted class

| Top1 predicted class | Error rows |
| --- | ---: |
| `机器/电气` | 12 |
| `塑料/橡胶` | 6 |
| `贱金属` | 4 |
| `化工` | 3 |
| `木浆/纸板` | 3 |
| `植物产品` | 2 |
| `石料/陶瓷/玻璃` | 1 |
| `纺织` | 1 |

### Largest pred -> gold error pairs

| Top1 pred -> silver label | Rows | Gold in Top3 | Gold in Top5 |
| --- | ---: | ---: | ---: |
| `机器/电气` -> `光学/精密` | 5 | 4 | 4 |
| `塑料/橡胶` -> `机器/电气` | 4 | 3 | 4 |
| `化工` -> `塑料/橡胶` | 3 | 3 | 3 |
| `机器/电气` -> `车辆/船舶` | 3 | 1 | 3 |
| `贱金属` -> `机器/电气` | 3 | 3 | 3 |
| `机器/电气` -> `贱金属` | 2 | 2 | 2 |
| `木浆/纸板` -> `机器/电气` | 2 | 2 | 2 |

### Top5 still misses in direct Top1

| Row | Top1 pred | Silver label | Confidence | Text |
| ---: | --- | --- | ---: | --- |
| 18049 | `石料/陶瓷/玻璃` | `杂项制品` | 0.959359 | `GLASS SHOWCASE` |
| 2746 | `塑料/橡胶` | `石料/陶瓷/玻璃` | 0.945713 | `SPC FLOORING` |
| 26264 | `机器/电气` | `光学/精密` | 0.810599 | `FRONT CRANK SHAFT OIL SEAL REAR CRANK SHAFT OIL SEAL CUMINS OEM DIPSTIC` |
| 11705 | `植物产品` | `食品/饮料/烟草` | 0.808346 | `BILBERRY EXTRACT INVOICE NO.XS2` |

## Candidate next guard

The strongest remaining actionable direct slice is:

| Direct slice | Rows | Top1 | Top5 | Errors |
| --- | ---: | ---: | ---: | ---: |
| Top1 `塑料/橡胶`, Top2 `机器/电气` | 41 | 90.24% | 97.56% | 4 |

Moving this slice from auto-accept to Top5 assistance would remove four current auto-accept errors at the cost of 41 fewer direct rows. Other slices are either too small or already above roughly 97% Top1, so further guards risk overfitting the silver-label validation set.
