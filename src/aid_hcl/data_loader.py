"""Kaggle data ingestion and harmonization for AZT1D and HUPA-UCM T1D cohorts."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

AZT1D_SLUG = "egoluxyz/azt1d-a-real-world-dataset-for-type-1-diabetes"
HUPA_SLUG = "beyzanurzsnan/hupa-ucm-diabetes-dataset"
KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_PATH = Path("data/processed/unified_cgm.parquet")

UNIFIED_COLUMNS = [
    "cohort",
    "subject_id",
    "timestamp",
    "glucose_mgdl",
    "basal_rate",
    "bolus_u",
    "correction_u",
    "carbs_g",
    "heart_rate",
    "steps",
    "calories",
    "device_mode",
    "bolus_type",
]

_MODE_PRIORITY = {"exercise": 2, "sleep": 1, "normal": 0}


def _has_nonempty_csvs(directory: Path) -> bool:
    """Return True if directory contains at least one non-empty CSV file."""
    if not directory.exists():
        return False
    return any(p.is_file() and p.stat().st_size > 0 for p in directory.glob("*.csv"))


def _download_and_extract_zip(slug: str, dest_dir: Path) -> None:
    """Download a public Kaggle dataset ZIP via HTTP and extract it to dest_dir."""
    url = KAGGLE_DOWNLOAD_URL.format(slug=slug)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Failed to download {slug}: HTTP {resp.status}")
        payload = resp.read()

    if not payload:
        raise RuntimeError(f"Empty download payload for {slug}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(dest_dir)

    if not _has_nonempty_csvs(dest_dir):
        raise RuntimeError(f"No non-empty CSV files extracted for {slug} in {dest_dir}")


def download_kaggle_datasets(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    force: bool = False,
) -> dict[str, Path]:
    """Download AZT1D and HUPA-UCM public Kaggle datasets into raw_dir.

    Skips downloading if the target subdirectory already contains non-empty CSVs
    unless force=True.
    """
    base = Path(raw_dir)
    targets = {
        "azt1d": (AZT1D_SLUG, base / "azt1d"),
        "hupa_ucm": (HUPA_SLUG, base / "hupa_ucm"),
    }
    paths: dict[str, Path] = {}
    for key, (slug, dest) in targets.items():
        if force or not _has_nonempty_csvs(dest):
            _download_and_extract_zip(slug, dest)
        paths[key] = dest
    return paths


def _extract_subject_num(filename: str) -> int:
    """Extract numeric identifier from subject filename for deterministic sorting."""
    match = re.search(r"(\d+)", filename)
    return int(match.group(1)) if match else 0


def _normalize_device_mode(series: pd.Series) -> pd.Series:
    """Map raw AZT1D DeviceMode values onto {'normal', 'sleep', 'exercise'}."""
    cleaned = series.fillna("").astype(str).str.strip().str.lower()
    out = pd.Series("normal", index=series.index, dtype="object")
    out[cleaned.str.contains("sleep", na=False)] = "sleep"
    out[cleaned.str.contains("exercise", na=False)] = "exercise"
    return out


def _pick_mode_by_priority(values: pd.Series) -> str:
    """Select highest-priority device mode within a 5-min bin."""
    best_mode = "normal"
    best_score = 0
    for val in values:
        score = _MODE_PRIORITY.get(val, 0)
        if score > best_score:
            best_score = score
            best_mode = val
    return best_mode


def _pick_first_nonempty(values: pd.Series) -> str:
    """Return the first non-empty string in a bin, or empty string."""
    for val in values:
        if isinstance(val, str) and val and val != "0":
            return val
    return ""


def _reindex_5min_grid(
    df: pd.DataFrame,
    cohort: str,
    subject_id: str,
) -> pd.DataFrame:
    """Reindex a single subject's binned data onto a continuous 5-minute grid."""
    if df.empty:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    grid = pd.date_range(df.index.min(), df.index.max(), freq="5min")
    aligned = df.reindex(grid)
    aligned.index.name = "timestamp"
    aligned = aligned.reset_index()

    aligned["cohort"] = cohort
    aligned["subject_id"] = subject_id
    aligned["basal_rate"] = aligned["basal_rate"].ffill(limit=12).fillna(0.0)
    for col in ("bolus_u", "correction_u", "carbs_g"):
        aligned[col] = aligned[col].fillna(0.0)
    aligned["device_mode"] = aligned["device_mode"].fillna("normal")
    aligned["bolus_type"] = aligned["bolus_type"].fillna("")
    return aligned[UNIFIED_COLUMNS]


def load_azt1d(raw_dir: str | Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load and normalize the AZT1D AID/HCL cohort onto a 5-minute grid."""
    azt_dir = Path(raw_dir) / "azt1d"
    files = sorted(azt_dir.glob("*.csv"), key=lambda p: _extract_subject_num(p.name))
    if not files:
        raise FileNotFoundError(f"No AZT1D CSV files found in {azt_dir}")

    frames: list[pd.DataFrame] = []
    for path in files:
        subj_num = _extract_subject_num(path.name)
        subject_id = f"AZT1D_{subj_num:02d}"

        raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        raw.columns = [c.strip() for c in raw.columns]

        glucose_col = "CGM" if "CGM" in raw.columns else "Readings (CGM / BGM)"
        ts = pd.to_datetime(raw["EventDateTime"], errors="coerce")
        valid_ts = ts.notna()
        raw = raw.loc[valid_ts].copy()
        raw["timestamp"] = ts.loc[valid_ts].dt.round("5min")

        basal = pd.to_numeric(raw["Basal"], errors="coerce")
        # Tandem exports occasionally encode basal in mU/hr (>10) instead of U/hr.
        basal = np.where(basal > 10.0, basal / 1000.0, basal)

        glucose = pd.to_numeric(raw[glucose_col], errors="coerce")
        glucose = glucose.where((glucose >= 20.0) & (glucose <= 600.0))

        work = pd.DataFrame(
            {
                "timestamp": raw["timestamp"],
                "glucose_mgdl": glucose,
                "basal_rate": pd.Series(basal, index=raw.index, dtype="float64"),
                "bolus_u": pd.to_numeric(raw["TotalBolusInsulinDelivered"], errors="coerce").fillna(0.0),
                "correction_u": pd.to_numeric(raw["CorrectionDelivered"], errors="coerce").fillna(0.0),
                "carbs_g": pd.to_numeric(raw["CarbSize"], errors="coerce").fillna(0.0),
                "device_mode": _normalize_device_mode(raw["DeviceMode"]),
                "bolus_type": raw["BolusType"].fillna("").astype(str).str.strip(),
            }
        )

        binned = work.groupby("timestamp", sort=True).agg(
            glucose_mgdl=("glucose_mgdl", "mean"),
            basal_rate=("basal_rate", "mean"),
            bolus_u=("bolus_u", "sum"),
            correction_u=("correction_u", "sum"),
            carbs_g=("carbs_g", "sum"),
            device_mode=("device_mode", _pick_mode_by_priority),
            bolus_type=("bolus_type", _pick_first_nonempty),
        )
        for col in ("heart_rate", "steps", "calories"):
            binned[col] = np.nan

        frames.append(_reindex_5min_grid(binned, cohort="AZT1D", subject_id=subject_id))

    return pd.concat(frames, ignore_index=True)


def load_hupa_ucm(raw_dir: str | Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load and normalize the HUPA-UCM free-living T1D cohort onto a 5-minute grid."""
    hupa_dir = Path(raw_dir) / "hupa_ucm"
    files = sorted(hupa_dir.glob("*.csv"), key=lambda p: _extract_subject_num(p.name))
    if not files:
        raise FileNotFoundError(f"No HUPA-UCM CSV files found in {hupa_dir}")

    frames: list[pd.DataFrame] = []
    for path in files:
        subj_num = _extract_subject_num(path.name)
        subject_id = f"HUPA_{subj_num:02d}"

        raw = pd.read_csv(path, sep=";", encoding="utf-8-sig", low_memory=False)
        raw.columns = [c.strip() for c in raw.columns]

        ts = pd.to_datetime(raw["time"], errors="coerce")
        valid_ts = ts.notna()
        raw = raw.loc[valid_ts].copy()
        raw["timestamp"] = ts.loc[valid_ts].dt.round("5min")

        glucose = pd.to_numeric(raw["glucose"], errors="coerce")
        glucose = glucose.where((glucose >= 20.0) & (glucose <= 600.0))

        # HUPA-UCM logs basal_rate in U per 5-minute bin; multiply by 12 for U/hr.
        basal_u_per_hr = pd.to_numeric(raw["basal_rate"], errors="coerce") * 12.0
        bolus = pd.to_numeric(raw["bolus_volume_delivered"], errors="coerce").fillna(0.0)

        work = pd.DataFrame(
            {
                "timestamp": raw["timestamp"],
                "glucose_mgdl": glucose,
                "basal_rate": basal_u_per_hr,
                "bolus_u": bolus,
                "correction_u": 0.0,
                "carbs_g": pd.to_numeric(raw["carb_input"], errors="coerce").fillna(0.0),
                "heart_rate": pd.to_numeric(raw["heart_rate"], errors="coerce"),
                "steps": pd.to_numeric(raw["steps"], errors="coerce"),
                "calories": pd.to_numeric(raw["calories"], errors="coerce"),
                "device_mode": "normal",
                "bolus_type": np.where(bolus > 0.0, "Standard", ""),
            }
        )

        binned = work.groupby("timestamp", sort=True).agg(
            glucose_mgdl=("glucose_mgdl", "mean"),
            basal_rate=("basal_rate", "mean"),
            bolus_u=("bolus_u", "sum"),
            correction_u=("correction_u", "sum"),
            carbs_g=("carbs_g", "sum"),
            heart_rate=("heart_rate", "mean"),
            steps=("steps", "sum"),
            calories=("calories", "sum"),
            device_mode=("device_mode", "first"),
            bolus_type=("bolus_type", _pick_first_nonempty),
        )

        frames.append(_reindex_5min_grid(binned, cohort="HUPA-UCM", subject_id=subject_id))

    return pd.concat(frames, ignore_index=True)


def _write_cache(df: pd.DataFrame, path: Path) -> None:
    """Persist unified DataFrame to Parquet or compressed CSV based on extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        compression = "gzip" if path.suffix == ".gz" else None
        df.to_csv(path, index=False, compression=compression)


def _read_cache(path: Path) -> pd.DataFrame:
    """Read unified DataFrame from Parquet or CSV cache."""
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, parse_dates=["timestamp"], low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def build_unified_dataset(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_path: str | Path = DEFAULT_PROCESSED_PATH,
    force: bool = False,
) -> pd.DataFrame:
    """Download (if needed), harmonize, and cache the unified AZT1D + HUPA-UCM dataset."""
    cache_path = Path(processed_path)
    if cache_path.exists() and not force:
        return _read_cache(cache_path)

    download_kaggle_datasets(raw_dir=raw_dir, force=force)
    azt_df = load_azt1d(raw_dir=raw_dir)
    hupa_df = load_hupa_ucm(raw_dir=raw_dir)

    unified = pd.concat([azt_df, hupa_df], ignore_index=True)
    unified = unified.sort_values(["cohort", "subject_id", "timestamp"]).reset_index(drop=True)
    for str_col in ("cohort", "subject_id", "device_mode", "bolus_type"):
        unified[str_col] = unified[str_col].fillna("").astype(str)

    _write_cache(unified, cache_path)
    return unified


def load_unified_dataset(
    path: str | Path | None = None,
    auto_build: bool = True,
) -> pd.DataFrame:
    """Load the cached unified dataset, optionally building it if absent."""
    target = Path(path) if path is not None else DEFAULT_PROCESSED_PATH
    if target.exists():
        return _read_cache(target)
    if auto_build:
        return build_unified_dataset(processed_path=target)
    raise FileNotFoundError(f"Unified dataset cache not found at {target}")
