# Week 1 baselines

## Per model

| tier   | split   |   n |   pass_rate |   cost_per_1k_requests_usd |   total_cost_usd |   latency_p50_ms |   latency_p95_ms |
|:-------|:--------|----:|------------:|---------------------------:|-----------------:|-----------------:|-----------------:|
| small  | test    |  90 |       0.833 |                      0.047 |            0.004 |         2521.650 |         4591.525 |
| medium | test    |  90 |       0.878 |                      0.349 |            0.031 |         2612.800 |         7395.160 |
| large  | test    |  90 |       0.922 |                      1.122 |            0.101 |         2167.000 |         7836.030 |
| small  | train   | 210 |       0.829 |                      0.047 |            0.010 |         2444.350 |         4304.810 |
| medium | train   | 210 |       0.838 |                      0.344 |            0.072 |         3064.900 |         7766.220 |
| large  | train   | 210 |       0.871 |                      1.110 |            0.233 |         2285.250 |         9084.255 |

## Pass rate by task (test split)

| tier   |   extraction |   math |   open_qa |   summarisation |
|:-------|-------------:|-------:|----------:|----------------:|
| small  |         1.00 |   1.00 |      0.67 |            0.62 |
| medium |         1.00 |   0.96 |      0.89 |            0.67 |
| large  |         1.00 |   0.96 |      0.89 |            0.83 |

Perfect-router upper bound (test): pass rate 98.9%, cost $0.208 per 1,000 requests.

Cost of all calls in this table (models + judge, cached or not): $2.1118. Model calls not served from cache this run: 840. Errors: 0.
