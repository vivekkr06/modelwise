# Week 2 routers

Routing between **small** and **medium**. Test split: 90 items. v1 threshold 0.89, picked on cross-validated train predictions (target: train quality >= always-medium minus 1%).

| policy         |   pass_rate |   cost_per_1k_usd |   cost_vs_medium |
|:---------------|------------:|------------------:|-----------------:|
| always small   |       0.856 |             0.145 |            0.233 |
| always medium  |       0.933 |             0.621 |            1.000 |
| always large   |       0.911 |             2.436 |            3.919 |
| v0 rules       |       0.933 |             0.621 |            1.000 |
| v1 learned     |       0.933 |             0.548 |            0.882 |
| perfect router |       0.956 |             0.220 |            0.353 |

## v1 vs always-medium (paired bootstrap, 95% interval)

- Quality change: +0.0% (from +0.0% to +0.0%)
- Cost saving: 12% (from 6% to 19%)
- A random mix at the same cost would score 92.1%; v1 scores 93.3%.

## v0 rule table (from train)

|               |   small |   medium | route   |
|:--------------|--------:|---------:|:--------|
| extraction    |    0.75 |     0.91 | medium  |
| math          |    0.91 |     0.98 | medium  |
| open_qa       |    0.81 |     0.95 | medium  |
| summarisation |    0.86 |     0.98 | medium  |

## Where v1 sends traffic (test)

| task          |   v1 share to small |
|:--------------|--------------------:|
| extraction    |                0.00 |
| math          |                0.71 |
| open_qa       |                0.00 |
| summarisation |                0.00 |
