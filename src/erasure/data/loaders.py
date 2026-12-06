"""Dataset loaders (spec section 7). Downloads are cached and their SHA-256 recorded in Dataset.meta.

- ACSIncome (folktables): primary; real temporal drift across survey years. Records ordered by year.
- UCI Adult: secondary; no natural time order, so drift is injected by the harness.
- Covertype (UCI): larger stream benchmark; kept in file order (rows are spatially ordered, a known
  source of drift). Binary target: Cover_Type == 2 (most frequent class) vs rest, so AUC is defined.
All features become float32 (one-hot for categoricals); labels int {0, 1}.
Cache directory defaults to <repo>/data_cache (git-ignored).
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = REPO / "data_cache"
ADULT_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
COVTYPE_URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"


@dataclass
class Dataset:
    name: str
    X: np.ndarray  # float32, (n, d)
    y: np.ndarray  # int8 {0, 1}
    period: np.ndarray  # int: stream period of each record (survey year for ACS; 0 otherwise)
    feature_names: list[str]
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (len(self.X) == len(self.y) == len(self.period)):
            raise ValueError("X, y, period lengths differ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
        tmp.rename(dest)
    return dest


def load_adult(cache_dir: Path = DEFAULT_CACHE) -> Dataset:
    import pandas as pd

    z = _download(ADULT_URL, Path(cache_dir) / "adult" / "adult.zip")
    cols = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
            "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country",
            "income"]
    with zipfile.ZipFile(z) as zf:
        frames = []
        for member, skip in (("adult.data", 0), ("adult.test", 1)):
            raw = zf.read(member).decode("utf-8")
            frames.append(pd.read_csv(io.StringIO(raw), header=None, names=cols, skiprows=skip,
                                      skipinitialspace=True, na_values="?"))
    df = pd.concat(frames, ignore_index=True).dropna().reset_index(drop=True)
    y = df.pop("income").str.rstrip(".").eq(">50K").astype(np.int8).to_numpy()
    cats = list(df.select_dtypes(exclude="number").columns)  # pandas 3: text columns have dtype "str"
    X = pd.get_dummies(df, columns=cats, dtype=np.float32)
    return Dataset("adult", X.to_numpy(np.float32), y, np.zeros(len(y), dtype=np.int32), list(X.columns),
                   {"url": ADULT_URL, "sha256": _sha256(z), "n": len(y)})


def load_covertype(cache_dir: Path = DEFAULT_CACHE, max_rows: int | None = None) -> Dataset:
    import gzip

    import pandas as pd

    z = _download(COVTYPE_URL, Path(cache_dir) / "covertype" / "covertype.zip")
    with zipfile.ZipFile(z) as zf:
        gz = [n for n in zf.namelist() if n.endswith(".gz")][0]
        with gzip.open(io.BytesIO(zf.read(gz))) as fh:
            df = pd.read_csv(fh, header=None, nrows=max_rows)
    y = (df.pop(df.columns[-1]) == 2).astype(np.int8).to_numpy()
    return Dataset("covertype", df.to_numpy(np.float32), y, np.zeros(len(y), dtype=np.int32),
                   [f"f{i}" for i in range(df.shape[1])],
                   {"url": COVTYPE_URL, "sha256": _sha256(z), "n": len(y), "target": "Cover_Type == 2"})


def load_acsincome(states: tuple[str, ...] = ("GA",), years: tuple[int, ...] = (2014, 2015, 2016, 2017, 2018),
                   cache_dir: Path = DEFAULT_CACHE) -> Dataset:
    from folktables import ACSDataSource, ACSIncome

    Xs, ys, ps = [], [], []
    files = {}
    for yr in years:
        src = ACSDataSource(survey_year=str(yr), horizon="1-Year", survey="person",
                            root_dir=str(Path(cache_dir) / "acs"))
        df = src.get_data(states=list(states), download=True)
        X, y, _ = ACSIncome.df_to_numpy(df)
        Xs.append(X.astype(np.float32)); ys.append(y.astype(np.int8)); ps.append(np.full(len(y), yr, dtype=np.int32))
    for p in sorted((Path(cache_dir) / "acs").rglob("*.csv")):
        files[str(p.relative_to(cache_dir))] = _sha256(p)
    return Dataset("acsincome", np.concatenate(Xs), np.concatenate(ys), np.concatenate(ps),
                   list(ACSIncome.features), {"states": list(states), "years": list(years), "files_sha256": files})
