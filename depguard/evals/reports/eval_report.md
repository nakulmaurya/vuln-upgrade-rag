# DepGuard Evaluation Report

| Metric | Value | Gate | Status |
| --- | --- | --- | --- |
| Pre-gate Recall@5 | 0.9344 | >= 0.85 | PASS |
| Post-gate Recall@5 | 0.9344 | >= 0.85 | PASS |
| Abstention Precision | 1.0000 | >= 0.90 | PASS |
| Citation Validity | 1.0000 | >= 1.00 | PASS |

- Breaking cases: 30 (pre-gate perfect: 27, post-gate perfect: 27)
- Clean/unanswerable cases: 20 (strictly abstained: 20)
- Citations returned: 0 (LLM stage stubbed)
- Overall: PASS

## Breaking cases with incomplete post-gate evidence

| Case | Package | Window | Status | Pre R@5 | Post R@5 | Missing expected chunks |
| --- | --- | --- | --- | --- | --- | --- |
| breaking-airflow-1.20.0 | airflow | 1.19.0 -> 1.20.0 | UPGRADE_REQUIRED | 0.50 | 0.50 | 63a50d8fc8b80eee |
| breaking-airflow-2.7.0 | airflow | 2.6.3 -> 2.7.0 | UPGRADE_REQUIRED | 0.33 | 0.33 | b4d9b25dca021fde, cc425a01f7f1eed5 |
| breaking-airflow-3.2.0 | airflow | 3.1.8 -> 3.2.0 | UPGRADE_REQUIRED | 0.20 | 0.20 | c026d5e5a1146247, a44fb9ec9b53ce40, 348149525db747d4, 17619d6e12ddb31b |

