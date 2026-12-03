# Evaluation of 20261128_201811

36 runs, 12 cases, modes A, B, C.

## Agreement of the system strategy with the expected strategy

Cells: matching runs / runs with an expected strategy.

| Device type | Mode A | Mode B | Mode C | All modes |
|---|---|---|---|---|
| laptop | 4/4 | 4/4 | 4/4 | 12/12 |
| smartphone | 1/3 | 1/3 | 1/3 | 3/9 |
| tablet | 2/4 | 2/4 | 2/4 | 6/12 |
| all | 7/11 | 7/11 | 7/11 | 21/33 |

## Guardrails triggered (runs per mode)

| Rule | Mode A | Mode B | Mode C |
|---|---|---|---|
| G1 Battery swollen or damaged (diagnostics) | 1 | 1 | 1 |
| G2 Data wipe not certified (diagnostics) | 2 | 2 | 2 |
| G3 Resale value above 500 EUR (master data) | 1 | 1 | 1 |
| G4 Assessment reports the inspection report as incomplete | 3 | 3 | 3 |
| G5 Disposition output invalid (schema, unknown strategy, no criterion ID) | 3 | 3 | 3 |
| no rule | 6 | 6 | 6 |

## Routing and human involvement (runs per mode)

| Mode | route approval | route order | route suggest | human involved | orders created |
|---|---|---|---|---|---|
| A | 0 | 0 | 12 | 12 | 0 |
| B | 12 | 0 | 0 | 12 | 10 |
| C | 6 | 6 | 0 | 6 | 10 |

## Human answers (runs per mode)

| Mode | approve | modify | reject |
|---|---|---|---|
| A | 7 | 3 | 2 |
| B | 7 | 3 | 2 |
| C | 3 | 1 | 2 |
