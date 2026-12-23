# Credit Card Fraud Detection

[Download the full dataset](https://github.com/saikumarsabhavat24/argus-fraud-detection/raw/refs/heads/main/data/creditcard.zip) (66 MiB ZIP)

The archive contains the original `creditcard.csv` used to train and evaluate Argus. It covers 284,807 European card payments over two days in September 2013, including 492 cases of fraud.

From the project root, run this once before training or opening the notebook.

```bash
python -m zipfile -e data/creditcard.zip data
```

The resulting file is `data/creditcard.csv`. Its SHA-256 checksum is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.

| Column | Meaning |
| --- | --- |
| Time | Seconds since the first payment |
| V1–V28 | Anonymized principal components |
| Amount | Payment amount in euros |
| Class | 1 for fraud, 0 for legitimate payments |

## Source and licenses

Worldline and the Machine Learning Group at Université libre de Bruxelles collected and analyzed these data. The [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/versions/3) lists the original research and suggested citations.

The database is available under the [Open Data Commons Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Its individual contents are available under the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). The CSV is unchanged.
