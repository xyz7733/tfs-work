# M6 rule-reduction heuristics vs certified minima

Entries: rules reached by the method (certified unless marked s = sampled only); '-' = no count up to the method's maximum meets the tolerance.

| curve | eps | free min | fixed min | forward_teacher | backward_teacher | forward_pool | merge | merge_tuned | l2_free | svd_rank |
|---|---|---|---|---|---|---|---|---|---|---|
| uiuc_01 | 0.01 | 3 | 3 | 5 | 5 | 5 | 5 | 3 | 3 | 5s |
| uiuc_01 | 0.02 | 3 | 3 | 4 | 4 | 4 | 5 | 3 | 3 | 4s |
| uiuc_01 | 0.05 | 3 | 3 | 4 | 3 | 4 | 4 | 3 | 3 | 4s |
| uiuc_02 | 0.01 | 3 | 4 | 5 | 5 | 7 | 5 | 3 | 3 | 5s |
| uiuc_02 | 0.02 | 3 | 3 | 5 | 5 | 6 | 5 | 3 | 3 | 5s |
| uiuc_02 | 0.05 | 3 | 3 | 5 | 4 | 6 | 5 | 3 | 3 | 4s |
| uiuc_03 | 0.01 | 3 | 3 | 5 | 5 | 7 | 5 | 3 | 3 | 5s |
| uiuc_03 | 0.02 | 3 | 3 | 5 | 5 | 6 | 5 | 3 | 3 | 5s |
| uiuc_03 | 0.05 | 3 | 3 | 5 | 4 | 6 | 5 | 3 | 3 | 5s |
| uiuc_04 | 0.01 | 3 | 4 | 5 | 5 | 5 | 5 | 4 | 4 | 5s |
| uiuc_04 | 0.02 | 3 | 3 | 5 | 5 | 4 | 5 | 3 | 3 | 5s |
| uiuc_04 | 0.05 | 3 | 3 | 4 | 5 | 4 | 5 | 3 | 3 | 5s |
| uiuc_05 | 0.01 | 3 | 3 | 5 | 5 | 5 | 5 | 3 | 3 | 5s |
| uiuc_05 | 0.02 | 3 | 3 | 4 | 4 | 4 | 5 | 3 | 3 | 5s |
| uiuc_05 | 0.05 | 2 | 2 | 4 | 4 | 3 | 4 | 3 | 3 | 4s |
| uiuc_06 | 0.01 | 3 | 3 | 5 | 5 | 4 | 5 | 3 | 3 | 5s |
| uiuc_06 | 0.02 | 3 | 3 | 4 | 4 | 4 | 5 | 3 | 3 | 4s |
| uiuc_06 | 0.05 | 3 | 3 | 4 | 4 | 3 | 4 | 3 | 3 | 4s |
