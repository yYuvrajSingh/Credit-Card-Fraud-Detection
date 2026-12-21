# Credit card fraud detection

**Yuvraj Singh** · Logistic regression · Python and scikit-learn

How many genuine payments would a fraud team have to review to catch one more fraud? I trained a classifier on 16,000 transactions and compared two alert thresholds on the same 4,000 test transactions.

![Lowering the cutoff caught 9 additional frauds and flagged 564 additional genuine payments](images/thresholds.png)

[Explore the notebook](notebooks/fraud_detection.ipynb) · [View the one-page summary](reports/fraud_detection_summary.pdf) · [Check the metrics](reports/metrics.csv)

## Why I looked beyond accuracy

Only 339 of the 20,000 transactions were fraudulent. Calling every payment genuine would give me **98.3% accuracy** and miss every fraud. I focused on two questions instead.

- **Recall** — Of the 68 frauds in the test set, how many did I catch?
- **Precision** — Of all the payments I flagged, how many were actually fraudulent?

| Score cutoff | Alerts | Fraud caught | Fraud missed | False alerts | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 512 | 55 | 13 | 457 | 80.9% | 10.7% | 0.190 |
| 0.20 | 1,085 | 64 | 4 | 1,021 | 94.1% | 5.9% | 0.111 |

Moving to 0.20 would add 573 reviews. Nine of those payments were frauds. That works out to **about 63 additional genuine payments flagged per additional fraud caught**.

I’d start with 0.50 if the team could review about 500 payments per 4,000 transactions. Before lowering it, I’d compare the cost of the extra reviews with the loss from the missed frauds. Neither cutoff has been validated for automatically blocking payments.

## How I built the model

1. I checked for missing values and duplicate transactions, then removed the transaction ID from the predictors.
2. I used a stratified 80/20 split to keep the fraud rate similar in both sets.
3. I fitted one-hot encoding and standardization on the training rows. I kept decimal values in transaction amounts, time gaps and risk scores.
4. I used balanced class weights so that mistakes on rare fraud cases carried more weight during training. I scored the test set once and applied both cutoffs to those scores.

![ROC and precision-recall curves for the balanced logistic regression model](images/curves.png)

The ROC-AUC was **0.9344** and average precision was **0.4399**. The curves describe how the model ranks transactions across cutoffs. The table shows what the review queue would look like at two specific cutoffs.

## What I would check next

The data has no customer identifier or full timestamp. I couldn’t test on unseen customers or on a later period. I’d also check whether the scam indicator and risk scores were available when the transaction was authorized. A field added during an investigation could make the model look better than it would be in practice.

I used the two cutoffs from my initial experiment. I’d choose a deployment threshold on a separate validation set using review capacity and fraud losses, then evaluate it on fresh data.

## Run locally

From the repository root with Python 3.12 installed, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m src.model
python -m unittest discover -s tests
```

The training command regenerates the CSV reports and both charts. The notebook includes saved outputs. To run it interactively, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab`.

### Why the figures changed slightly

My first notebook converted every column to integers after encoding. This dropped the fractional part of numeric values. I reproduced the [earlier results](reports/original.csv) using the same split. Keeping decimals reduced false alerts from 461 to 457 at 0.50 and from 1,028 to 1,021 at 0.20. The number of frauds detected stayed the same.

[Dataset and field notes](data/README.md) · [Training code](src/model.py) · [Tests](tests/test_model.py)
