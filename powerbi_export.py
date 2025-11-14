"""powerbi_export.py

Generate CSV datasets tailored for Power BI from available processed data.

Outputs (CSV files saved under `outputs/powerbi/`):
 - injury_level.csv       : one row per injury (player + injury details)
 - player_summary.csv     : per-player aggregates (total injuries, avg/median recovery, last injury)
 - club_summary.csv       : per-club aggregates (injury counts, avg recovery)
 - injurytype_summary.csv : per-injury-type stats (count, median, min, max)
 - monthly_trends.csv     : monthly injuries counts and avg recovery

Behavior:
 - If `outputs/players_cleaned.csv` exists it will be used as the input source.
 - Otherwise the script will attempt to parse `Final-player.txt` (Python literal) and
   flatten injuries. The parsing is defensive and will skip records it can't parse.

Usage:
    python powerbi_export.py

This script is intentionally dependency-light (pandas + pathlib + os).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
import ast
from datetime import datetime
from dateutil.parser import parse as dateparse


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / 'outputs' / 'powerbi'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_processed_players():
    # Prefer cleaned CSV if available
    candidates = [ROOT / 'outputs' / 'players_cleaned.csv', ROOT / 'players_cleaned.csv']
    for p in candidates:
        if p.exists():
            try:
                df = pd.read_csv(p)
                print(f"Loaded cleaned players CSV: {p}")
                return df
            except Exception as e:
                print(f"Could not read {p}: {e}")
    return None


def parse_final_player_txt():
    txt = ROOT / 'Final-player.txt'
    if not txt.exists():
        print("No Final-player.txt found.")
        return None

    content = txt.read_text(encoding='utf-8')
    try:
        data = ast.literal_eval(content)
    except Exception as e:
        print(f"Failed to parse Final-player.txt with ast.literal_eval: {e}")
        return None

    rows = []
    for rec in data:
        # Expecting tuple: (id, name, club, club_value, birth, weight, height, country, role, foot, transfers, injuries)
        try:
            player_id = rec[0]
            name = rec[1]
            club = rec[2]
            club_value = rec[3]
            birth = rec[4]
            weight = rec[5]
            height = rec[6]
            country = rec[7]
            role = rec[8]
            foot = rec[9]
            transfers = rec[10]
            injuries = rec[11] or []
        except Exception:
            # unexpected shape
            continue

        for inj in injuries:
            # injury might be a dict or tuple/list. Try to extract common fields.
            try:
                if isinstance(inj, dict):
                    inj_type = inj.get('injury', inj.get('type'))
                    start = inj.get('date_from') or inj.get('start') or inj.get('start_date')
                    end = inj.get('date_to') or inj.get('end') or inj.get('end_date')
                    days = inj.get('days') or inj.get('recovery') or inj.get('duration')
                else:
                    # if tuple/list, try to pick by index
                    inj_type = inj[0] if len(inj) > 0 else None
                    start = inj[1] if len(inj) > 1 else None
                    end = inj[2] if len(inj) > 2 else None
                    days = inj[3] if len(inj) > 3 else None
            except Exception:
                inj_type = None
                start = None
                end = None
                days = None

            rows.append({
                'player_id': player_id,
                'player_name': name,
                'club': club,
                'club_value': club_value,
                'birth_date': birth,
                'weight': weight,
                'height': height,
                'country': country,
                'role': role,
                'foot': foot,
                'injury_type': inj_type,
                'injury_start': start,
                'injury_end': end,
                'recovery_days': days,
            })

    if not rows:
        return None
    return pd.DataFrame(rows)


def ensure_dates(df, start_col='injury_start', end_col='injury_end', birth_col='birth_date'):
    for c in (start_col, end_col, birth_col):
        if c in df.columns:
            # Try day-first parsing (many sources use DD/MM/YYYY). Allow fallback parsing.
            df[c] = pd.to_datetime(df[c], errors='coerce', dayfirst=True, infer_datetime_format=True)


def compute_bmi(df):
    if 'weight' in df.columns and 'height' in df.columns:
        try:
            df['weight'] = pd.to_numeric(df['weight'], errors='coerce')
            df['height'] = pd.to_numeric(df['height'], errors='coerce')
            df['bmi'] = df.apply(lambda r: r['weight'] / (r['height'] ** 2) if pd.notna(r['weight']) and pd.notna(r['height']) and r['height'] > 0 else np.nan, axis=1)
        except Exception:
            df['bmi'] = np.nan
    else:
        df['bmi'] = np.nan


def build_injury_level(df):
    # normalize columns and ensure dates
    ensure_dates(df)
    compute_bmi(df)

    df_out = df.copy()
    # standardize recovery_days numeric
    if 'recovery_days' in df_out.columns:
        df_out['recovery_days'] = pd.to_numeric(df_out['recovery_days'], errors='coerce')

    # season field (year-month of injury_start)
    df_out['injury_month'] = df_out['injury_start'].dt.to_period('M').astype(str)

    # if injury_start parsing failed for many rows, warn the user
    if df_out['injury_start'].isna().all():
        print('Warning: all injury_start values are NaT after parsing. Check source date formats.')
    return df_out


def build_player_summary(inj_df):
    grp = inj_df.groupby(['player_id', 'player_name'])
    summary = grp.agg(
        total_injuries=('injury_type', 'count'),
        avg_recovery=('recovery_days', 'mean'),
        median_recovery=('recovery_days', 'median'),
        min_recovery=('recovery_days', 'min'),
        max_recovery=('recovery_days', 'max'),
        last_injury_date=('injury_start', 'max'),
    ).reset_index()

    # days since last injury
    summary['days_since_last_injury'] = (pd.Timestamp.now().normalize() - summary['last_injury_date']).dt.days
    return summary


def build_club_summary(inj_df):
    grp = inj_df.groupby('club')
    summary = grp.agg(
        injuries_count=('injury_type', 'count'),
        unique_players=('player_id', pd.Series.nunique),
        avg_recovery=('recovery_days', 'mean')
    ).reset_index()
    return summary


def build_injurytype_summary(inj_df):
    grp = inj_df.groupby('injury_type')
    summary = grp.agg(
        count=('injury_type', 'count'),
        median_days=('recovery_days', 'median'),
        min_days=('recovery_days', 'min'),
        max_days=('recovery_days', 'max')
    ).reset_index().sort_values('count', ascending=False)
    return summary


def build_monthly_trends(inj_df):
    tmp = inj_df.copy()
    tmp['injury_month'] = tmp['injury_start'].dt.to_period('M').dt.to_timestamp()
    grp = tmp.groupby('injury_month').agg(
        injuries_count=('injury_type', 'count'),
        avg_recovery=('recovery_days', 'mean')
    ).reset_index()
    grp['injury_month'] = grp['injury_month'].dt.strftime('%Y-%m')
    return grp


def save_csv(df, name):
    path = OUTPUT_DIR / name
    df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(df)} rows)")


def main():
    # Try processed CSV first
    inj_df = read_processed_players()

    if inj_df is None:
        inj_df = parse_final_player_txt()

    if inj_df is None or inj_df.empty:
        print("No input data available to build Power BI datasets.")
        return

    # standardize column names from common variants -> our expected names
    col_map = {}
    if 'name' in inj_df.columns and 'player_name' not in inj_df.columns:
        col_map['name'] = 'player_name'
    if 'id' in inj_df.columns and 'player_id' not in inj_df.columns:
        col_map['id'] = 'player_id'
    if 'birth' in inj_df.columns and 'birth_date' not in inj_df.columns:
        col_map['birth'] = 'birth_date'
    if 'injuries_list' in inj_df.columns and 'injuries' not in inj_df.columns:
        col_map['injuries_list'] = 'injuries'
    if col_map:
        inj_df = inj_df.rename(columns=col_map)
        print(f"Standardized columns: {col_map}")

    # Ensure expected columns exist; if the cleaned CSV already had one-row-per-injury then skip transformation
    # If dataset appears to be player-level (no injury_start column), attempt to expand injuries column
    if 'injury_start' not in inj_df.columns and 'injuries' in inj_df.columns:
        # try to explode injuries (if injuries column contains lists/strings)
        try:
            # Safely evaluate the injuries cell-by-cell with fallbacks.
            def safe_eval_injuries(x):
                if not isinstance(x, str):
                    return x
                try:
                    return ast.literal_eval(x)
                except Exception:
                    # try a relaxed replacement (parentheses -> brackets) and retry
                    s = x.replace('(', '[').replace(')', ']')
                    try:
                        return ast.literal_eval(s)
                    except Exception:
                        # fallback: extract tuple-like substrings and eval them individually
                        import re
                        tuples = re.findall(r"\([^\)]*\)", x)
                        out = []
                        for t in tuples:
                            try:
                                out.append(ast.literal_eval(t))
                            except Exception:
                                continue
                        return out

            inj_df['injuries'] = inj_df['injuries'].apply(safe_eval_injuries)
            rows = []
            for _, r in inj_df.iterrows():
                base = r.drop(labels=['injuries']).to_dict()
                for inj in (r['injuries'] or []):
                    # try to map inj to cols
                    if isinstance(inj, dict):
                        base2 = base.copy()
                        base2.update({
                            'injury_type': inj.get('injury') or inj.get('type'),
                            'injury_start': inj.get('date_from') or inj.get('start'),
                            'injury_end': inj.get('date_to') or inj.get('end'),
                            'recovery_days': inj.get('days') or inj.get('duration')
                        })
                        rows.append(base2)
                    else:
                        # tuple/list
                        parts = list(inj)
                        # Detect and skip transfer-like tuples: many player rows have a
                        # transfers/history list that looks like (from, to, season, date).
                        # If the 3rd element is a season like '16/17' we should skip it.
                        try:
                            import re
                            season_like = False
                            if len(parts) > 2 and isinstance(parts[2], str):
                                if re.match(r"^\s*\d{2}/\d{2}\s*$", parts[2]):
                                    season_like = True
                            if season_like:
                                # skip transfer-like record
                                continue
                        except Exception:
                            pass
                        # Heuristic: try to extract any date/duration info from tuple parts.
                        def extract_dates_and_days(parts_list):
                            starts = []
                            days_val = None
                            for p in parts_list:
                                if not isinstance(p, str):
                                    continue
                                s = p.strip()
                                # try to find explicit numeric days
                                m = re.search(r"(\d{1,4})\s*(?:day|days|jours|jrs)?", s, flags=re.IGNORECASE)
                                if m and days_val is None:
                                    try:
                                        days_val = int(m.group(1))
                                    except Exception:
                                        pass
                                # try parsing as a date
                                try:
                                    dt = dateparse(s, dayfirst=True, fuzzy=True)
                                    # accept reasonable years
                                    if 1900 < dt.year <= datetime.now().year + 1:
                                        starts.append(dt)
                                except Exception:
                                    pass
                            # return first two dates as start/end if available
                            start = starts[0] if len(starts) > 0 else None
                            end = starts[1] if len(starts) > 1 else None
                            return start, end, days_val
                        # Try to extract dates/days heuristically from the tuple/list
                        start_h, end_h, days_h = extract_dates_and_days(parts)
                        base2 = base.copy()
                        base2.update({
                            'injury_type': parts[0] if len(parts) > 0 else None,
                            'injury_start': start_h if start_h is not None else (parts[1] if len(parts) > 1 else None),
                            'injury_end': end_h if end_h is not None else (parts[2] if len(parts) > 2 else None),
                            'recovery_days': days_h if days_h is not None else (parts[3] if len(parts) > 3 else None),
                        })
                        rows.append(base2)
            inj_df = pd.DataFrame(rows)
            print(f"Expanded injuries -> {len(inj_df)} injury rows (from players input)")
            # Attempt to parse dates (dayfirst) and compute recovery_days when missing
            ensure_dates(inj_df, start_col='injury_start', end_col='injury_end', birth_col='birth_date')
            if 'recovery_days' in inj_df.columns:
                inj_df['recovery_days'] = pd.to_numeric(inj_df['recovery_days'], errors='coerce')
            # fill recovery_days from date diffs when possible
            if 'injury_start' in inj_df.columns and 'injury_end' in inj_df.columns:
                try:
                    delta = (pd.to_datetime(inj_df['injury_end'], dayfirst=True, errors='coerce') - pd.to_datetime(inj_df['injury_start'], dayfirst=True, errors='coerce')).dt.days
                    inj_df['recovery_days'] = inj_df['recovery_days'].fillna(delta)
                except Exception:
                    pass
        except Exception as e:
            print(f"Could not expand injuries column: {e}")

    # If we have injury_start present but it's all empty, attempt to coerce common string columns
    if 'injury_start' in inj_df.columns and inj_df['injury_start'].isna().all():
        # try a global parse with dayfirst=True
        try:
            inj_df['injury_start'] = pd.to_datetime(inj_df['injury_start'], dayfirst=True, errors='coerce', infer_datetime_format=True)
        except Exception:
            pass

    # Now build datasets
    inj_level = build_injury_level(inj_df)
    player_summary = build_player_summary(inj_level)
    club_summary = build_club_summary(inj_level)
    injurytype_summary = build_injurytype_summary(inj_level)
    monthly_trends = build_monthly_trends(inj_level)

    # Save CSVs
    save_csv(inj_level, 'injury_level.csv')
    save_csv(player_summary, 'player_summary.csv')
    save_csv(club_summary, 'club_summary.csv')
    save_csv(injurytype_summary, 'injurytype_summary.csv')
    save_csv(monthly_trends, 'monthly_trends.csv')


if __name__ == '__main__':
    main()
