# Error Analysis Summary

- Total hold-out cases: `16,000`
- False Negative cases: `8`
- False Positive cases: `592`
- Uncertain probability 0.45-0.55 cases: `71`

## Interpretation

- False Negative cases are the highest-priority review target because they represent missed APS failures.
- False Positive cases represent unnecessary inspection alerts and should be balanced against missed-failure cost.
- Uncertain cases are useful candidates for threshold and feature review.