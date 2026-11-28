"""DDXPlus loading and parsing.

DDXPlus (Fansi Tchango et al., NeurIPS 2022) ships three CSV files of synthetic patients plus
two JSON files describing the evidences (symptoms and antecedents) and the 49 pathologies.
This module downloads the English release from Figshare, parses the list-valued columns once
and caches each split as parquet, so notebooks and training scripts load it in seconds.

Evidence tokens follow the release format:
    * binary evidence:            "E_91"
    * categorical / multi-choice: "E_54_@_V_112"  (evidence E_54 with value V_112)
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "ddxplus" / "raw"
PROCESSED_DIR = ROOT / "data" / "ddxplus" / "processed"

SPLITS = ("train", "validate", "test")
VALUE_SEP = "_@_"

# Figshare article 20043374 (English version of DDXPlus, CC-BY).
FIGSHARE_FILES = {
    "README.md": 40495496,
    "release_evidences.json": 40495562,
    "release_conditions.json": 62657140,
    "release_test_patients.zip": 40495565,
    "release_validate_patients.zip": 40495571,
    "release_train_patients.zip": 40495568,
}


def download_ddxplus(raw_dir: Path = RAW_DIR) -> None:
    """Download and unzip the English DDXPlus release into ``raw_dir`` (skips existing files)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, file_id in FIGSHARE_FILES.items():
        target = raw_dir / name.removesuffix(".zip")
        if target.exists():
            continue
        dest = raw_dir / name
        urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{file_id}", dest)
        if name.endswith(".zip"):
            with zipfile.ZipFile(dest) as zf:
                zf.extractall(raw_dir)
            dest.unlink()


def load_evidences(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """One row per evidence code: question, type (B/C/M), symptom vs antecedent, value meanings."""
    raw = json.loads((raw_dir / "release_evidences.json").read_text())
    rows = []
    for code, ev in raw.items():
        rows.append(
            {
                "evidence": code,
                "question": ev["question_en"],
                "data_type": ev["data_type"],
                "is_antecedent": bool(ev["is_antecedent"]),
                "code_question": ev["code_question"],
                "default_value": ev["default_value"],
                "n_values": len(ev["possible-values"]),
                "value_meaning": {k: v["en"] for k, v in ev["value_meaning"].items()},
            }
        )
    return pd.DataFrame(rows).set_index("evidence")


def load_conditions(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """One row per pathology, indexed by the English name used in the patient files.

    The JSON is keyed by the French name; the patient CSVs use ``cond-name-eng``.
    Severity: 1 = most severe, 5 = least severe.
    """
    raw = json.loads((raw_dir / "release_conditions.json").read_text())
    rows = [
        {
            "pathology": c["cond-name-eng"],
            "name_fr": c["cond-name-fr"],
            "icd10": c["icd10-id"],
            "severity": int(c["severity"]),
            "n_symptoms": len(c["symptoms"]),
            "n_antecedents": len(c["antecedents"]),
        }
        for c in raw.values()
    ]
    return pd.DataFrame(rows).set_index("pathology").sort_index()


def _parse_evidence_list(s: str) -> list[str]:
    # "['E_53', 'E_54_@_V_112']" -> ["E_53", "E_54_@_V_112"]; codes never contain quotes or commas.
    inner = s.strip()[1:-1]
    return [tok.strip().strip("'") for tok in inner.split(",") if tok.strip()]


def _parse_differential(s: str) -> list[list]:
    # Pathology names contain no apostrophes, so swapping quotes yields valid JSON.
    return json.loads(s.replace("'", '"'))


def _parse_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    df["evidences"] = df["evidences"].map(_parse_evidence_list)
    diff = df.pop("differential_diagnosis").map(_parse_differential)
    df["ddx_names"] = diff.map(lambda d: [p for p, _ in d])
    df["ddx_probs"] = diff.map(lambda d: [float(q) for _, q in d])
    df["sex"] = df["sex"].astype("category")
    df["pathology"] = df["pathology"].astype("category")
    df["age"] = df["age"].astype(np.int16)
    return df


def load_split(split: str, raw_dir: Path = RAW_DIR, cache_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load one split (``train``, ``validate`` or ``test``) with list columns already parsed.

    Columns: age, sex, pathology, evidences (list[str]), initial_evidence,
    ddx_names (list[str]), ddx_probs (list[float]).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    cache = cache_dir / f"{split}.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        df["sex"] = df["sex"].astype("category")
        df["pathology"] = df["pathology"].astype("category")
        return df
    df = _parse_split(raw_dir / f"release_{split}_patients")
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def evidence_code(token: str) -> str:
    """'E_54_@_V_112' -> 'E_54'; binary tokens are returned unchanged."""
    return token.split(VALUE_SEP, 1)[0]


def build_evidence_matrix(
    evidence_lists: pd.Series, vocab: list[str] | None = None, level: str = "token"
) -> tuple[sparse.csr_matrix, list[str]]:
    """Binary patient x evidence matrix.

    level="token" keeps value-specific tokens (E_54_@_V_112); level="code" collapses them to
    the evidence code (E_54). Tokens outside ``vocab`` are dropped, so the vocabulary should be
    fitted on the training split only.
    """
    if level not in ("token", "code"):
        raise ValueError("level must be 'token' or 'code'")
    lists = evidence_lists if level == "token" else evidence_lists.map(
        lambda toks: sorted({evidence_code(t) for t in toks})
    )
    if vocab is None:
        vocab = sorted({t for toks in lists for t in toks})
    index = {t: i for i, t in enumerate(vocab)}
    indptr = [0]
    indices: list[int] = []
    for toks in lists:
        cols = {index[t] for t in toks if t in index}
        indices.extend(sorted(cols))
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.uint8)
    mat = sparse.csr_matrix(
        (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(lists), len(vocab)),
    )
    return mat, vocab


if __name__ == "__main__":
    download_ddxplus()
    for s in SPLITS:
        d = load_split(s)
        print(f"{s:9s} {len(d):>9,d} patients -> {PROCESSED_DIR / (s + '.parquet')}")
