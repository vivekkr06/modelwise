# Week 2 cascade

Cheap model **small**, fallback **medium**, verifier **small**. Test split: 90 items. Thresholds picked on cross-validated train predictions (target: train quality >= always-medium minus 1%).

| policy         |   pass_rate |   cost_per_1k_usd |   cost_vs_medium |   escalated |   latency_p50_ms |   latency_p95_ms |
|:---------------|------------:|------------------:|-----------------:|------------:|-----------------:|-----------------:|
| always small   |       0.856 |             0.145 |            0.233 |     nan     |         1845.100 |        38700.565 |
| always medium  |       0.933 |             0.621 |            1.000 |     nan     |         2761.600 |        10359.440 |
| always large   |       0.911 |             2.436 |            3.919 |     nan     |         3499.300 |        17106.220 |
| v1 prompt-only |       0.933 |             0.548 |            0.882 |     nan     |         3665.850 |        20116.260 |
| v2a signals    |       0.922 |             0.583 |            0.937 |       0.733 |         5318.150 |        38700.565 |
| v2b + verifier |       0.922 |             0.680 |            1.094 |       0.733 |         5758.200 |        39120.865 |
| perfect router |       0.956 |             0.220 |            0.353 |     nan     |          nan     |          nan     |

## Against always-medium (paired bootstrap, 95% interval)

- **v1 prompt-only** (threshold 0.89): quality +0.0% (+0.0% to +0.0%), cost saving 12% (6% to 19%)
- **v2a signals** (threshold 0.88): quality -1.1% (-3.3% to +0.0%), cost saving 6% (-4% to 18%)
- **v2b + verifier** (threshold 0.88): quality -1.1% (-3.3% to +0.0%), cost saving -9% (-21% to 3%)

## Escalation rate by task (test)

| task          |   v2a |   v2b |
|:--------------|------:|------:|
| extraction    |  1.00 |  1.00 |
| math          |  0.00 |  0.00 |
| open_qa       |  1.00 |  1.00 |
| summarisation |  1.00 |  1.00 |

## Is the verifier informative? (train)

Mean confidence when small passed: 0.97; when it failed: 0.96. Unreadable verdicts: 0.
