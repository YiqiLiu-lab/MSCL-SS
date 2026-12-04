"""Read source tables without sorting, imputing or modifying the source workbook."""
from pathlib import Path
import pandas as pd


def inspect_time(raw,column,require_regular=False):
    if column not in raw.columns:raise ValueError(f'Missing time column: {column}')
    time=pd.to_datetime(raw[column],errors='raise')
    if time.isna().any() or not time.is_monotonic_increasing or time.duplicated().any():
        raise ValueError('Timestamps must be present, unique and strictly increasing; data are not automatically sorted')
    delta=time.diff().dropna().dt.total_seconds()
    regular=bool(len(delta)>0 and delta.nunique()==1)
    if require_regular and not regular:raise ValueError('Row-lag model requires regular timestamps; resolve gaps explicitly')
    return dict(column=column,regular=regular,interval_seconds=float(delta.iloc[0]) if regular else None,
        start=str(time.iloc[0]),end=str(time.iloc[-1]),
        caution='File timestamps do not by themselves verify original physical sampling period')


def read_table(path, sheet=None):
    suffix=Path(path).suffix.lower()
    if suffix in {'.xlsx','.xlsm'}:
        raw=pd.read_excel(path,sheet_name=0 if sheet is None else sheet,engine='openpyxl')
    elif suffix=='.csv':
        raw=pd.read_csv(path)
    else:
        raise ValueError('Supported input formats: .csv, .xlsx, .xlsm')
    raw.columns=[str(c).strip() for c in raw.columns]
    if raw.columns.duplicated().any():
        raise ValueError('Duplicate column names after trimming whitespace')
    return raw
