"""Train the classifier and compare the two cutoffs from the original analysis."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "credit_card_fraud_2026.csv"


def split_data(df):
    x = df.drop(columns=["transaction_id", "is_fraud"])
    y = df["is_fraud"]
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)


def train(x, y):
    categories = x.select_dtypes(include=["object", "string"]).columns.tolist()
    encoder = ColumnTransformer(
        [("category", OneHotEncoder(drop="first", handle_unknown="ignore",
                                    sparse_output=False), categories)],
        remainder="passthrough",
    )
    model = make_pipeline(
        encoder,
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    return model.fit(x, y)


def evaluate(y, scores):
    rows = []
    for cutoff in (0.50, 0.20):
        tn, fp, fn, tp = confusion_matrix(y, scores >= cutoff, labels=[0, 1]).ravel()
        rows.append(dict(
            threshold=cutoff, detected=tp, missed=fn, false_alerts=fp,
            genuine_cleared=tn, alerts=tp + fp,
            recall=tp / (tp + fn), precision=tp / max(tp + fp, 1),
            f1=2 * tp / (2 * tp + fp + fn), accuracy=(tp + tn) / len(y),
            roc_auc=roc_auc_score(y, scores),
            average_precision=average_precision_score(y, scores),
        ))
    return pd.DataFrame(rows).set_index("threshold")


def original_scores(x_train, x_test, y_train):
    """Reproduce the notebook's integer conversion as a separate comparison."""
    def truncate(frame):
        out = frame.copy()
        for col in frame.select_dtypes(include="float"):
            out[col] = frame[col].astype(int)
        return out

    model = train(truncate(x_train), y_train)
    return model.predict_proba(truncate(x_test))[:, 1]


if __name__ == "__main__":
    x_train, x_test, y_train, y_test = split_data(pd.read_csv(DATA))
    model = train(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]
    results = ROOT / "reports"
    results.mkdir(exist_ok=True)
    for name, values in [("metrics", scores),
                         ("original", original_scores(x_train, x_test, y_train))]:
        table = evaluate(y_test, values)
        print(name, table.round(5).to_string())
        table.to_csv(results / f"{name}.csv", float_format="%.8f")
    from src.charts import draw
    draw(y_test, scores)
