# Week 1 baselines

## Per model

| tier   | split   |   n |   pass_rate |   cost_per_1k_requests_usd |   total_cost_usd |   latency_p50_ms |   latency_p95_ms |
|:-------|:--------|----:|------------:|---------------------------:|-----------------:|-----------------:|-----------------:|
| small  | test    |  90 |       0.856 |                      0.145 |            0.013 |         1845.100 |        38700.565 |
| medium | test    |  90 |       0.933 |                      0.621 |            0.056 |         2761.600 |        10359.440 |
| large  | test    |  90 |       0.911 |                      2.436 |            0.219 |         3499.300 |        17106.220 |
| small  | train   | 210 |       0.833 |                      0.172 |            0.036 |         1896.900 |        45917.820 |
| medium | train   | 210 |       0.957 |                      0.754 |            0.158 |         3167.650 |        14746.805 |
| large  | train   | 210 |       0.967 |                      2.667 |            0.560 |         3377.850 |        22619.110 |

## Pass rate by task (test split)

| tier   |   extraction |   math |   open_qa |   summarisation |
|:-------|-------------:|-------:|----------:|----------------:|
| small  |         0.79 |   0.96 |      0.83 |            0.83 |
| medium |         0.79 |   1.00 |      0.94 |            1.00 |
| large  |         0.83 |   0.96 |      0.89 |            0.96 |

Perfect-router upper bound (test): pass rate 95.6%, cost $0.365 per 1,000 requests.

Cost of all calls in this table (models + judge, cached or not): $2.8417. Model calls not served from cache this run: 900. Errors: 0.
