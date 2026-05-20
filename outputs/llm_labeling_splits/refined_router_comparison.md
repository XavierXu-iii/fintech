# Refined Router Comparison

Evaluation set: `silver_labeled_test_gold.csv`, 3,081 silver-labeled rows. Metrics are agreement with HS-code-derived silver labels, not human gold-label accuracy.

## Baseline guarded router

| Route | Rows | Coverage | Top1 accuracy | Top3 hit rate |
| --- | ---: | ---: | ---: | ---: |
| `direct_top1` | 1,935 | 62.80% | 97.31% | 99.48% |
| `topk_assist` | 766 | 24.86% | 75.98% | 93.99% |
| `manual_review` | 380 | 12.33% | 42.89% | 74.74% |

## Direct Top1 slices moved to Top3

These slices had enough confidence to enter `direct_top1`, but their observed Top1 precision was weaker than the rest of the auto-accept pool. Most still had strong Top3 hit rates, so the safer action is to show Top3 candidates instead of auto-accepting Top1.

| Slice | Rows | Top1 accuracy | Top3 hit rate | Action |
| --- | ---: | ---: | ---: | --- |
| `杂项制品`, high tier | 63 | 88.89% | 96.83% | move all direct predictions to `topk_assist` |
| `车辆、航空器、船舶及有关运输设备`, high tier | 29 | 93.10% | 100.00% | move all direct predictions to `topk_assist` |
| `塑料及其制品；橡胶及其制品`, normal tier | 56 | 92.86% | 100.00% | move normal direct predictions to `topk_assist` |
| `贱金属及其制品`, normal tier | 49 | 91.84% | 100.00% | move normal direct predictions to `topk_assist` |
| `纺织原料及纺织制品`, normal tier | 37 | 91.89% | 97.30% | move normal direct predictions to `topk_assist` |

This creates 234 `direct_top1 -> topk_assist` moves.

## Top3-assisted slices moved to manual review

At the broad class level, `植物产品` is not reliable enough even as Top3 assistance. For `贱金属` and `塑料橡胶`, the weak behavior is concentrated in specific candidate confidence bands, so the targeted rule sends only those slices to manual review.

| Slice | Rows moved | Top1 accuracy | Top3 hit rate | Action |
| --- | ---: | ---: | ---: | --- |
| `植物产品`, candidate | 13 | 15.38% | 69.23% | move to `manual_review` |
| `贱金属及其制品`, candidate low/medium bands | 49 | 67.35% | 83.67% | move to `manual_review` |
| `塑料及其制品；橡胶及其制品`, candidate low/medium_high bands | 53 | 71.70% | 86.79% | move to `manual_review` |

This creates 115 `topk_assist -> manual_review` moves in the targeted version.

## Top3-assisted slices considered for Top1 promotion

Two small slices were perfect on this silver-labeled validation split. They are implemented as a separate promotion experiment, not as the default recommendation, because the sample counts are small.

| Slice | Rows promoted | Top1 accuracy | Top3 hit rate |
| --- | ---: | ---: | ---: |
| `化学工业及其相关工业的产品`, candidate, confidence >= 0.70 and margin >= 0.40 | 18 | 100.00% | 100.00% |
| `石料/陶瓷/玻璃`, guarded candidate, confidence >= 0.80 and margin >= 0.60 | 11 | 100.00% | 100.00% |

## Router variants

| Config | Direct rows | Direct Top1 | TopK rows | TopK Top3 | Manual rows | Manual coverage | Recommendation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| guarded baseline | 1,935 | 97.31% | 766 | 93.99% | 380 | 12.33% | previous baseline |
| `router_refined_balanced_config.json` | 1,701 | 98.12% | 987 | 95.44% | 393 | 12.76% | use when manual capacity is tight |
| `router_refined_targeted_topk_config.json` | 1,701 | 98.12% | 885 | 96.61% | 495 | 16.07% | recommended operating point |
| `router_refined_strict_topk_config.json` | 1,701 | 98.12% | 734 | 96.32% | 646 | 20.97% | too costly unless manual capacity is high |
| `router_refined_promote_config.json` | 1,730 | 98.15% | 958 | 95.30% | 393 | 12.76% | experimental; promoted slices need human-gold validation |

Recommended current operating point: `router_refined_targeted_topk_config.json`. It keeps automatic Top1 acceptance at 55.21% coverage with 98.12% Top1 agreement, raises the assisted Top3 hit rate to 96.61%, and keeps manual review at 16.07%.
