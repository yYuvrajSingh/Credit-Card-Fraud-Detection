# Transaction data

The CSV has one row per transaction. It contains 19,661 genuine transactions and 339 labeled frauds. There are 26 columns, including an ID and the target. The file has no missing values. Its publisher, collection period and redistribution terms are unverified.

| Group | Columns |
|---|---|
| Label | `is_fraud` (1 for fraud, 0 for genuine) |
| Identifier excluded from training | `transaction_id` |
| Payment details | `amount_usd`, `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| Timing and activity | `hours_since_last_txn`, `txn_count_last_24h`, `time_of_day_hour`, `day_of_week`, `velocity_score` |
| Location | `is_foreign_transaction`, `distance_from_home_km`, `ip_country_mismatch`, `billing_shipping_mismatch` |
| Account | `customer_age`, `card_age_months`, `account_balance_usd`, `prior_disputes` |
| Other signals | `is_new_merchant`, `used_vpn`, `cvv_retry_count`, `is_ai_generated_scam_attempt`, `merchant_risk_score` |

The data does not document how the scores were calculated or when the scam indicator was assigned. The experiment assumes all inputs were available at scoring time.
