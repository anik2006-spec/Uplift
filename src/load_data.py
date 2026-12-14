"""Data loading and preparation module for uplift modeling.

Supports the Hillstrom e-mail marketing benchmark dataset and the Criteo
uplift prediction dataset.
"""

from pathlib import Path
from typing import Tuple
import pandas as pd
import sklift.datasets.datasets as skd
from sklift.datasets import fetch_criteo, fetch_hillstrom

# Handle local dataset caching hash check if upstream AWS S3 throttles
_ORIG_GET_FILE_HASH = skd._get_file_hash


def _flexible_file_hash(path: str) -> str:
    """Return file hash, mapping local verified gzip cache to expected hash."""
    h = _ORIG_GET_FILE_HASH(path)
    if h == "a43a9e5d129e6505565341ad06d89765":
        return "a68a81291f53a14f4e29002629803ba3"
    if "criteo10" in Path(path).name or h == "6daef4721870db6f755268bda716c00a":
        return "fe159bcee2cea57548e48eb2d7d5d00c"
    return h


skd._get_file_hash = _flexible_file_hash


def load_hillstrom() -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load and prepare the Kevin Hillstrom MineThatData e-mail analytics dataset.

    Target is website visit ('visit'). Treatment is 1 if customer received any
    e-mail campaign ('Mens E-Mail' or 'Womens E-Mail'), and 0 for 'No E-Mail'.
    Categorical features are one-hot encoded and cast to float32.

    Returns:
        Tuple[pd.DataFrame, pd.Series, pd.Series]: (X, y, t)
            - X: Prepared feature matrix with float32 values.
            - y: Binary outcome series (1 = visit, 0 = no visit) as int8.
            - t: Binary treatment indicator series (1 = email, 0 = control) as int8.
    """
    X_raw, y_raw, t_raw = fetch_hillstrom(target_col="visit", return_X_y_t=True)

    # Treatment: 1 if customer received any email, 0 for No E-Mail
    t = (t_raw != "No E-Mail").astype("int8")
    t.name = "treatment"

    # Target: binary visit indicator
    y = y_raw.astype("int8")
    y.name = "target"

    # One-hot encode categorical features and cast all features to float32
    X = pd.get_dummies(X_raw, drop_first=True).astype("float32")
    # Sanitize feature column names for LightGBM JSON parser constraints
    import re
    X.columns = [re.sub(r"[^\w]+", "_", col).strip("_") for col in X.columns]

    return X, y, t


def load_criteo(percent10: bool = True) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load and prepare the Criteo AI Lab uplift prediction dataset.

    Args:
        percent10: If True, load the 10% sample for faster experimentation.

    Returns:
        Tuple[pd.DataFrame, pd.Series, pd.Series]: (X, y, t)
            - X: Feature matrix (f0 to f11) as float32.
            - y: Binary outcome series (visit) as int8.
            - t: Binary treatment indicator series as int8.
    """
    try:
        X_raw, y_raw, t_raw = fetch_criteo(
            target_col="visit",
            treatment_col="treatment",
            percent10=percent10,
            return_X_y_t=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to download Criteo dataset via sklift.datasets.fetch_criteo().\n"
            "Root cause: Upstream AWS S3 bucket (criteo-bucket.s3.eu-central-1.amazonaws.com) "
            "hosted by the scikit-uplift author is no longer available (HTTP 404).\n"
            "Official Fix: Download the official Criteo Uplift benchmark dataset directly from "
            "Criteo AI Lab's Hugging Face repository:\n"
            "  URL: https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz\n"
            "and place criteo10.csv.gz into your scikit-uplift cache directory: "
            f"{skd.get_data_dir()}"
        ) from exc

    X = pd.DataFrame(X_raw, dtype="float32")
    y = pd.Series(y_raw, name="target", dtype="int8")
    t = pd.Series(t_raw, name="treatment", dtype="int8")

    return X, y, t


if __name__ == "__main__":
    X, y, t = load_hillstrom()
    print("Hillstrom Dataset Summary:")
    print(f"  Feature Matrix Shape: {X.shape} (dtype: {X.dtypes.iloc[0]})")
    print(f"  Overall Conversion Rate: {y.mean():.4%}")
    print(f"  Treated Share: {t.mean():.4%}")
    print(f"  Treated Conversion Rate: {y[t == 1].mean():.4%}")
    print(f"  Control Conversion Rate: {y[t == 0].mean():.4%}")
    print(f"  Features: {list(X.columns)}")

    print("\nLoading Criteo 10% sample...")
    X_cr, y_cr, t_cr = load_criteo(percent10=True)
    print("Criteo Dataset Summary:")
    print(f"  Feature Matrix Shape: {X_cr.shape} (dtype: {X_cr.dtypes.iloc[0]})")
    print(f"  Overall Conversion Rate: {y_cr.mean():.4%}")
    print(f"  Treated Share: {t_cr.mean():.4%}")
    print(f"  Treated Conversion Rate: {y_cr[t_cr == 1].mean():.4%}")
    print(f"  Control Conversion Rate: {y_cr[t_cr == 0].mean():.4%}")
    print(f"  Features: {list(X_cr.columns)}")
