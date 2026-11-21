# Email Uplift Targeting

Who should get which email, measured on a **real randomised test**: 64,000 customers were randomly sent a men's
email, a women's email or no email (Hillstrom MineThatData challenge, 2008), and visits, purchases and spend were tracked for
two weeks. Average effects, subgroup effects, four uplift models, and the value of each targeting policy on held-out customers.

**What it shows**
- **Both emails work, the men's email more.** Men's email: **+7.66 pp visits** and **+$0.77 spend per customer**;
  women's email: +4.52 pp and +$0.42. All six effects survive a Holm correction.
- **The women's email only works for women's-wear buyers** (+7.31 pp visits vs +1.11 pp for everyone
  else; interaction p < 0.001). The men's email lifts visits about equally in every subgroup.
- **Uplift models find that pattern and nothing else.** For the women's email the s-learner (chosen on validation) beats random
  targeting on held-out customers: emailing the top half reaches **82%** of the incremental visits. For the men's email no model beat
  random on validation, so the pipeline flags "no targeting signal".
- **The honest bottom line.** On held-out profit, no targeting policy significantly beats sending everyone the men's email:
  the best model policy adds $56 per 1,000 customers (95% CI -60 to +168) while sending half as many
  emails. Only 0.90% of customers bought, so spend is too sparse to separate the policies.

![Who responds](reports/01_who_responds.png)

## Data and randomisation check
`scripts/get_data.sh` downloads the file and checks its SHA-256. Arms: 21,307 men's / 21,387 women's / 21,306 control
(equal allocation p = 0.90). Largest covariate imbalance: |SMD| = 0.0137 (zip_code_Rural), far below the 0.1 bar.
Baseline rates: visit 14.68%, purchase 0.90%, spend $1.05 per customer.

## Average effects (difference in means vs no email)
| Email | Outcome | No email | Email | Effect | 95% CI | Relative | Holm p |
|---|---|---|---|---|---|---|---|
| Men's email | visit | 10.62% | 18.28% | **7.66 pp** | 7.00 pp to 8.32 pp | +72% | <0.001 |
| Men's email | conversion | 0.57% | 1.25% | **0.68 pp** | 0.50 pp to 0.86 pp | +119% | <0.001 |
| Men's email | spend | $0.65 | $1.42 | **$0.77** | $0.49 to $1.05 | +118% | <0.001 |
| Women's email | visit | 10.62% | 15.14% | **4.52 pp** | 3.89 pp to 5.16 pp | +43% | <0.001 |
| Women's email | conversion | 0.57% | 0.88% | **0.31 pp** | 0.15 pp to 0.47 pp | +54% | <0.001 |
| Women's email | spend | $0.65 | $1.08 | **$0.42** | $0.17 to $0.68 | +65% | 0.001 |

Bootstrap CIs (in `reports/results.json`) agree with the Welch CIs.

## Subgroups (visit lift, interaction test vs the rest, Holm-adjusted)
| Subgroup | Customers | Men's email | Women's email | Women's interaction p |
|---|---|---|---|---|
| bought mens last year | 23,527 | 8.16 pp | 2.17 pp | <0.001 |
| bought womens last year | 23,433 | 8.26 pp | 7.31 pp | <0.001 |
| new customer | 21,458 | 7.53 pp | 5.04 pp | 0.332 |
| web channel | 18,727 | 7.56 pp | 4.57 pp | 0.917 |
| spent over 350 | 9,685 | 9.01 pp | 5.22 pp | 0.548 |

## Uplift models (outcome: visit; 50% train, 20% validation, 30% test)
Qini coefficient = area between the model's Qini curve and random targeting, per 1,000 customers. Higher is better; random = 0.

**Women's email** (average test visit lift 5.19 pp)

| Model | Validation Qini | Test Qini | Visit lift in top 30% |
|---|---|---|---|
| s learner **(chosen)** | 2.49 | 4.27 | 8.16 pp |
| t learner | 1.4 | 3.66 | 8.28 pp |
| x learner | 1.74 | 3.72 | 8.23 pp |
| class transformation | 0.42 | 2.46 | 7.07 pp |

**Men's email** (average test visit lift 7.67 pp): every model scored at or below random on validation
(s learner -0.94, t learner -0.78, x learner -0.43, class transformation -0.15), so targeting the men's email is not supported.

![Qini](reports/02_qini_womens.png)

## Policy value on held-out customers (inverse propensity weighting)
Each arm had a 1/3 chance, so any "who gets what" policy can be valued without bias from the randomised data.
Profit = 30% margin on spend − $0.10 per email (**assumed**; not in the data). Differences vs the reference with 95% bootstrap CIs.

| Policy | Emailed | Visits per 1,000 | Profit per 1,000 | vs men's email to everyone |
|---|---|---|---|---|
| No email | 0.00% | 105 | $236 | -33 (-189 to +113) |
| Men's email to everyone **(reference)** | 100.00% | 180 | $269 | +0 (+0 to +0) |
| Women's email to everyone | 100.00% | 154 | $174 | -94 (-244 to +54) |
| Rule: men-only buyers get men's, others women's | 100.00% | 176 | $229 | -40 (-144 to +59) |
| Model: best email for each customer | 100.00% | 178 | $248 | -20 (-103 to +55) |
| Model: best email, top 50% only | 50.00% | 142 | $324 | +56 (-60 to +168) |

Decision: send the men's email to everyone. Re-test model targeting with a larger test: detecting the women's email's
0.311 pp purchase lift alone needs 11,590 customers per arm (α = 0.05, power 0.8).

## API
`uvicorn eut.api:app --port 8080`: `POST /recommend` takes one customer (validated with Pydantic) and returns predicted visit uplift for
each email and the recommended one; `POST /predict` batches; `GET /effects` returns the average effects.

## Run
```bash
pip install -e ".[dev]"
bash scripts/get_data.sh
python -m eut.run && python -m eut.charts      # ~30 s
pytest -q                                      # 6 tests (synthetic data for unit tests, real artifacts for the API test)
```

## Limitations
- A two-week window from 2008; effects on long-term value are unknown.
- Margin and email cost are assumptions; with real margins the profit ranking may change, the visit and spend effects will not.
- Subgroups were chosen from the data's own fields, not pre-registered; Holm correction limits but does not remove that risk.
