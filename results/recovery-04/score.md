**Score 1.393** (geometric mean of ratios 1.393; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 6.11)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.157 | 255.6 | 182.1 | 1.404 | 1.16 / 1.83 | 106 | yes | -0.0026 / 0.0131 |
| burst | 48/56 | 56 | 0.236 | 203.1 | 114.9 | 1.768 | 1.06 / 18.58 | 408 | yes | 0.0003 / 0.0172 |
| hetero | 30/30 | 30 | 0.197 | 152.5 | 128.5 | 1.187 | 1.06 / 2.67 | 166 | yes | 0.0001 / 0.0451 |
| tiny | 60/60 | 60 | 0.155 | 387.4 | 302.8 | 1.279 | 1.02 / 1.37 | 198 | yes | 0.0014 / 0.0709 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.09724235534668, 'without_A': 5.099937796592712, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.09667181968689, 'without_A': 5.092285633087158, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.16471791267395, 'without_A': 5.164840817451477, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.0628098547458649, 'learned': True}; garbage {'P_with_Q': 0.716639875485002, 'P_with_garbage': 0.7168464020164802, 'delta': 0.00020652653147823496, 'pass': True}
