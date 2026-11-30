"""Parse the `desc` field of the Montgomery County 911 dataset.

`desc` packs several fields separated by ';' in three known layouts:

    addr; twp; Station 351; 2019-05-01 @ 09:47:14;          (EMS calls)
    addr; twp; 2017-10-09 @ 14:23:02-Station:STA2;          (Fire calls)
    addr; twp; 2016-10-02 @ 15:37:29;                       (Traffic calls, no station)

Some rows have a blank twp ("addr; ; ...") or a placeholder timestamp ("-- @ ::").

The script:
  1. Splits `desc` into desc_addr, desc_twp, desc_timeStamp, desc_station_raw (+ desc_extra for
     any token that doesn't match a known pattern).
  2. Compares addr / twp / timeStamp against the parsed values. If the column is missing and
     desc has a value, the column is filled from desc. If both exist and differ, the row is written
     to a conflicts file.
  3. Extracts a normalized station id (e.g. "351", "308A", "27") when possible.

Usage (from project root):
    python scripts/parse_desc.py
    python scripts/parse_desc.py --input data/911.csv --output data/911_parsed.csv --conflicts data/desc_conflicts.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TS_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})\s*@\s*(?P<time>\d{2}:\d{2}:\d{2})(?:-Station:?\s*(?P<station>.*))?$")
TS_PLACEHOLDER_RE = re.compile(r"^-*\s*@\s*:*(?:-Station:?\s*(?P<station>.*))?$")  # "-- @ ::"
STATION_RE = re.compile(r"^Station:?\s*(?P<station>.*)$", re.IGNORECASE)
STATION_ID_RE = re.compile(r"^(?:STA)?(?P<id>\d+(?:[A-Z]\d*)?)(?:FD|RAD)?$")  # 351, 308A, 3A12, STA27, 56FD

FIELDS = ["addr", "twp", "timeStamp"]


def split_desc(desc: str) -> dict:
    """Split one desc string into its components."""
    out = {"desc_addr": np.nan, "desc_twp": np.nan, "desc_timeStamp": np.nan,
           "desc_station_raw": np.nan, "desc_extra": np.nan}
    if not isinstance(desc, str):
        return out

    tokens = [t.strip() for t in desc.strip().rstrip(";").split(";")]
    extra = []

    # The first two tokens are always address and township (verified across the dataset).
    if len(tokens) > 0 and tokens[0]:
        out["desc_addr"] = tokens[0]
    if len(tokens) > 1 and tokens[1]:
        out["desc_twp"] = tokens[1]

    # Remaining tokens are identified by pattern, not by position.
    for tok in tokens[2:]:
        if not tok:
            continue
        if m := TS_RE.match(tok):
            out["desc_timeStamp"] = f"{m['date']} {m['time']}"
            if m["station"] is not None:
                out["desc_station_raw"] = m["station"].strip()
        elif m := TS_PLACEHOLDER_RE.match(tok):
            if m["station"] is not None:
                out["desc_station_raw"] = m["station"].strip()
        elif m := STATION_RE.match(tok):
            out["desc_station_raw"] = m["station"].strip()
        else:
            extra.append(tok)

    if out["desc_station_raw"] == "":
        out["desc_station_raw"] = np.nan
    if extra:
        out["desc_extra"] = "; ".join(extra)
    return out


def normalize_station(raw) -> str | float:
    """'STA27' -> '27', '308A' -> '308A', '56FD' -> '56', '39RAD' -> '39'; 'EMS', 'FIRE' -> NaN."""
    if not isinstance(raw, str):
        return np.nan
    m = STATION_ID_RE.match(raw.strip().upper())
    return m["id"] if m else np.nan


def norm_text(s: pd.Series) -> pd.Series:
    """Upper-case, trim and collapse internal whitespace; empty strings become NaN."""
    s = s.astype("string").str.upper().str.strip().str.replace(r"\s+", " ", regex=True)
    return s.mask(s == "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "911.csv")
    ap.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "911_parsed.csv")
    ap.add_argument("--conflicts", type=Path, default=PROJECT_ROOT / "data" / "desc_conflicts.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df):,} rows from {args.input}")

    # 1. Split desc
    parsed = pd.DataFrame([split_desc(d) for d in df["desc"]], index=df.index)
    df = pd.concat([df, parsed], axis=1)

    # 3. Station id
    df["station_id"] = df["desc_station_raw"].map(normalize_station)

    # 2. Compare / fill / collect conflicts
    df["filled_from_desc"] = ""
    conflicts = []
    for field in FIELDS:
        dcol = f"desc_{field}"
        if field == "timeStamp":
            col_val = pd.to_datetime(df[field], errors="coerce")
            desc_val = pd.to_datetime(df[dcol], errors="coerce")
            differs = col_val != desc_val
        else:
            col_val, desc_val = norm_text(df[field]), norm_text(df[dcol])
            differs = (col_val != desc_val).fillna(False).astype(bool)

        col_missing, desc_missing = col_val.isna(), desc_val.isna()

        fill = col_missing & ~desc_missing
        df.loc[fill, field] = df.loc[fill, dcol]
        df.loc[fill, "filled_from_desc"] += field + ";"

        conflict = ~col_missing & ~desc_missing & differs
        if conflict.any():
            conflicts.append(pd.DataFrame({
                "row": df.index[conflict], "field": field,
                "column_value": df.loc[conflict, field], "desc_value": df.loc[conflict, dcol],
                "desc": df.loc[conflict, "desc"],
            }))

        print(f"{field:10s} | filled from desc: {fill.sum():>6,} | conflicts: {conflict.sum():>6,} | "
              f"missing in both: {(col_missing & desc_missing).sum():>6,}")

    df["filled_from_desc"] = df["filled_from_desc"].str.rstrip(";").replace("", np.nan)

    print(f"Station id extracted: {df['station_id'].notna().sum():,} rows "
          f"({df['desc_station_raw'].notna().sum():,} had a station token)")
    print(f"Rows with unrecognized desc tokens: {df['desc_extra'].notna().sum():,}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved parsed dataset -> {args.output}")

    conflicts_df = (pd.concat(conflicts, ignore_index=True) if conflicts
                    else pd.DataFrame(columns=["row", "field", "column_value", "desc_value", "desc"]))
    conflicts_df.to_csv(args.conflicts, index=False)
    print(f"Saved {len(conflicts_df):,} conflicts -> {args.conflicts}")


if __name__ == "__main__":
    main()
