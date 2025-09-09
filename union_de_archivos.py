import os
import re
import sys
import unicodedata
import time
import itertools
import concurrent.futures as futures
from datetime import datetime
from typing import Optional, Tuple, Set

import pandas as pd
try:
    from rapidfuzz import fuzz
except Exception:  # pragma: no cover
    fuzz = None  # Will check at runtime


def normalize_text(value: Optional[object]) -> str:
    """Normalize text for joining.

    Steps:
    - Convert to string, lowercase, strip
    - Remove accents/diacritics (NFKD -> ASCII)
    - Replace non-alphanumeric with single spaces
    - Collapse multiple spaces
    """
    if value is None:
        return ""
    text = str(value).strip().lower()
    if not text:
        return ""
    # Remove accents/diacritics
    text = (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    # Replace non-alphanumeric with space
    text = re.sub(r"[^a-z0-9]+", " ", text)
    # Collapse spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Stopwords and tokens to ignore when creating token-set keys
STOPWORDS_ES: Set[str] = {
    "de",
    "la",
    "el",
    "los",
    "las",
    "para",
    "con",
    "por",
    "en",
    "y",
    "a",
    "al",
    "del",
    "un",
    "una",
    "unos",
    "unas",
    "su",
    "sus",
    "tu",
    "tus",
    "mi",
    "mis",
}

PACKAGING_TOKENS: Set[str] = {
    "pack",
    "paq",
    "paquete",
    "caja",
    "bot",
    "botella",
    "botellas",
    "unidad",
    "unidades",
    "uni",
}

MEASURE_TOKENS: Set[str] = {
    # Common measure tokens (we drop these to focus on product base names)
    "kg",
    "kgs",
    "kilo",
    "kilos",
    "g",
    "gr",
    "gramo",
    "gramos",
    "l",
    "lt",
    "lts",
    "litro",
    "litros",
    "ml",
    "m",
    "mts",
    "mt",
    "metro",
    "metros",
    "cm",
    "mm",
    "oz",
}


def token_set_key(value: Optional[object]) -> str:
    """Create a token-set key robust to order, punctuation, accents, units and counts.

    - Normalize base text
    - Split into tokens
    - Drop stopwords, packaging and measurement tokens
    - Drop tokens that are numeric or alpha-numeric quantities (e.g., 500, 500ml)
    - Drop very short tokens (<2 chars)
    - Return sorted unique tokens joined by a single space
    """
    base = normalize_text(value)
    if not base:
        return ""
    tokens = base.split(" ")
    filtered: Set[str] = set()
    for tok in tokens:
        if not tok or len(tok) < 2:
            continue
        if tok in STOPWORDS_ES or tok in PACKAGING_TOKENS or tok in MEASURE_TOKENS:
            continue
        # Skip numbers and number+letters (e.g., 500, 500ml, 12x)
        if tok.isdigit() or re.match(r"^\d+[a-z]+$", tok):
            continue
        filtered.add(tok)
    if not filtered:
        return ""
    return " ".join(sorted(filtered))


def tokenize_from_key(token_key: str) -> Set[str]:
    if not token_key:
        return set()
    return {tok for tok in token_key.split(" ") if tok}


# ---- Dosage parsing and compatibility checks ----
_MASS_UNITS = {"mg": 1.0, "g": 1000.0, "mcg": 0.001, "ug": 0.001}
_VOL_UNITS = {"ml": 1.0, "l": 1000.0}


def _to_float(num: str) -> Optional[float]:
    try:
        return float(num.replace(",", "."))
    except Exception:
        return None


def parse_strengths(text: str) -> dict:
    """Extract dosage info from text.

    Returns dict with optional keys: mass_mg, volume_ml, ratio_mg_per_ml
    """
    result: dict = {}
    if not text:
        return result
    s = normalize_text(text)

    # mg/ml ratio
    m = re.search(r"(\d+[\.,]?\d*)\s*(mg|g|mcg|ug)\s*/\s*(\d+[\.,]?\d*)\s*(ml|l)", s)
    if m:
        mass_val = _to_float(m.group(1))
        mass_unit = m.group(2)
        vol_val = _to_float(m.group(3))
        vol_unit = m.group(4)
        if mass_val is not None and vol_val is not None:
            mass_mg = mass_val * _MASS_UNITS.get(mass_unit, 1.0)
            vol_ml = vol_val * _VOL_UNITS.get(vol_unit, 1.0)
            if vol_ml:
                result["ratio_mg_per_ml"] = mass_mg / vol_ml

    # standalone mass
    for mm in re.finditer(r"(\d+[\.,]?\d*)\s*(mg|g|mcg|ug)", s):
        mass_val = _to_float(mm.group(1))
        unit = mm.group(2)
        if mass_val is None:
            continue
        mg = mass_val * _MASS_UNITS.get(unit, 1.0)
        # Keep the maximum mass encountered to avoid tiny microgram noise
        prev = result.get("mass_mg")
        if prev is None or mg > prev:
            result["mass_mg"] = mg

    # standalone volume
    for vv in re.finditer(r"(\d+[\.,]?\d*)\s*(ml|l)", s):
        vol_val = _to_float(vv.group(1))
        unit = vv.group(2)
        if vol_val is None:
            continue
        ml = vol_val * _VOL_UNITS.get(unit, 1.0)
        prev = result.get("volume_ml")
        if prev is None or ml > prev:
            result["volume_ml"] = ml

    return result


def strengths_compatible(left_txt: str, right_txt: str) -> bool:
    """Return True if strengths are compatible (no contradictory mg/ml).

    - If both sides have ratio mg/ml, compare within 3% relative tolerance
    - If both have mass_mg, compare within 2% relative tolerance
    - If both have volume_ml, compare within 2% relative tolerance
    - If a value exists only on one side, do not block on that alone
    """
    ls = parse_strengths(left_txt)
    rs = parse_strengths(right_txt)

    def rel_close(a: float, b: float, tol: float) -> bool:
        if a == 0 and b == 0:
            return True
        denom = max(abs(a), abs(b), 1e-9)
        return abs(a - b) / denom <= tol

    if "ratio_mg_per_ml" in ls and "ratio_mg_per_ml" in rs:
        if not rel_close(ls["ratio_mg_per_ml"], rs["ratio_mg_per_ml"], 0.03):
            return False

    if "mass_mg" in ls and "mass_mg" in rs:
        if not rel_close(ls["mass_mg"], rs["mass_mg"], 0.02):
            return False

    if "volume_ml" in ls and "volume_ml" in rs:
        if not rel_close(ls["volume_ml"], rs["volume_ml"], 0.02):
            return False

    return True


def _process_left_batch(
    batch: list[tuple[int, str, Set[str]]],
    token_to_right_ids: dict[str, Set[int]],
    token_freq: dict[str, int],
    right_id_to_norm: dict[int, str],
    score_threshold: int,
    max_candidates_per_left: int,
):
    results: list[tuple[int, int, int]] = []
    for left_id, lnorm, ltokens in batch:
        if not ltokens:
            continue
        # Prefer intersection over rare tokens to prune candidates
        rare_tokens = sorted(ltokens, key=lambda t: token_freq.get(t, 10**9))[:2]
        candidate_sets = [token_to_right_ids.get(tok, set()) for tok in rare_tokens]
        candidate_ids: Set[int] = set()
        if candidate_sets:
            candidate_ids = set.intersection(*candidate_sets) if len(candidate_sets) > 1 else set(candidate_sets[0])
        if not candidate_ids:
            for tok in ltokens:
                candidate_ids |= token_to_right_ids.get(tok, set())
        if not candidate_ids:
            continue
        if len(candidate_ids) > max_candidates_per_left:
            # heuristic: prefer candidates with more token overlap
            overlap_counts = []
            for rid in candidate_ids:
                # Approximate overlap by counting shared tokens quickly using token_to_right_ids membership
                # Note: We don't have rtokens here; approximate by frequency (lower freq => higher specificity)
                shared_estimate = sum(1 for tok in ltokens if rid in token_to_right_ids.get(tok, ()))
                overlap_counts.append((rid, shared_estimate))
            overlap_counts.sort(key=lambda x: x[1], reverse=True)
            candidate_ids = {rid for rid, _ in overlap_counts[:max_candidates_per_left]}

        best_score = -1
        best_rid = None
        for rid in candidate_ids:
            rnorm = right_id_to_norm.get(rid, "")
            if not rnorm:
                continue
            # Filter by dosage compatibility before scoring to avoid mismatching strengths
            if not strengths_compatible(lnorm, rnorm):
                continue
            score = fuzz.token_set_ratio(lnorm, rnorm)
            if score > best_score:
                best_score = score
                best_rid = rid
        if best_rid is not None and best_score >= score_threshold:
            results.append((left_id, int(best_rid), int(best_score)))
    return results


def _promote_header_if_needed(df: pd.DataFrame, expected_cols: Tuple[str, ...]) -> pd.DataFrame:
    """Try to detect header rows when files have extra preface rows.

    If none of the current columns match expected names, look for a row
    that contains those names and promote it to header.
    """
    expected_keys = {normalize_text(c) for c in expected_cols}
    current_keys = {normalize_text(c) for c in df.columns}
    if expected_keys & current_keys:
        return df

    # Try to find a header row in the first 30 rows
    lookahead = min(30, len(df))
    for i in range(lookahead):
        row = df.iloc[i].astype(str).tolist()
        row_keys = {normalize_text(c) for c in row}
        if expected_keys & row_keys:
            new_header = df.iloc[i]
            df2 = df.iloc[i + 1 :].copy()
            df2.columns = [str(x).strip() for x in new_header]
            return df2
    return df


def load_dataframe(xlsx_path: str, csv_path: str, expected_cols: Tuple[str, ...]) -> pd.DataFrame:
    """Load a DataFrame from XLSX if possible, otherwise from CSV.

    - Prefers XLSX if the file exists and can be read.
    - Falls back to CSV with UTF-8, then Latin-1 if needed.
    - Ensures column names are stripped of surrounding whitespace.
    """
    if os.path.exists(xlsx_path):
        try:
            df = pd.read_excel(xlsx_path, header=0)
            df.columns = [str(c).strip() for c in df.columns]
            df = _promote_header_if_needed(df, expected_cols)
            print(f"Loaded Excel: {xlsx_path} -> {len(df)} rows, {len(df.columns)} cols")
            return df
        except Exception as exc:
            print(
                f"Warning: Failed to read {xlsx_path} as Excel ({exc}). Falling back to CSV if available.",
                file=sys.stderr,
            )
    # CSV fallbacks
    if os.path.exists(csv_path):
        # Try UTF-8
        try:
            df = pd.read_csv(csv_path)
            df.columns = [str(c).strip() for c in df.columns]
            df = _promote_header_if_needed(df, expected_cols)
            print(f"Loaded CSV (utf-8): {csv_path} -> {len(df)} rows, {len(df.columns)} cols")
            return df
        except Exception:
            pass
        # Try Latin-1
        try:
            df = pd.read_csv(csv_path, encoding="latin-1")
            df.columns = [str(c).strip() for c in df.columns]
            df = _promote_header_if_needed(df, expected_cols)
            print(f"Loaded CSV (latin-1): {csv_path} -> {len(df)} rows, {len(df.columns)} cols")
            return df
        except Exception as exc:
            print(
                f"Error: Failed to read CSV {csv_path} with utf-8 and latin-1 ({exc}).",
                file=sys.stderr,
            )
    raise FileNotFoundError(
        f"Could not load dataframe. Ensure either {xlsx_path} or {csv_path} exists and is readable."
    )


def find_column(df: pd.DataFrame, desired_name: str) -> str:
    """Find a column in df that matches desired_name ignoring case and accents.

    Returns the actual column name in the DataFrame.
    Raises KeyError if not found.
    """
    normalized_to_actual = {}
    for col in df.columns:
        key = normalize_text(col)
        normalized_to_actual[key] = col
    desired_key = normalize_text(desired_name)
    if desired_key in normalized_to_actual:
        return normalized_to_actual[desired_key]
    # Fallback: partial contains match on normalized names
    candidates = [
        actual for norm, actual in normalized_to_actual.items() if desired_key in norm
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise KeyError(
            f"Ambiguous column match for '{desired_name}'. Candidates: {candidates}"
        )
    raise KeyError(
        f"Column '{desired_name}' not found. Available columns: {list(df.columns)}"
    )


def perform_join(
    listadeprecios_df: pd.DataFrame,
    tarifario_df: pd.DataFrame,
    left_col_hint: str = "Descripcion",
    right_col_hint: str = "PRODUCTO",
    score_threshold_override: Optional[int] = None,
    max_candidates_override: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize and join two DataFrames on text columns.

    Returns (merged, left_unmatched, right_unmatched).
    """
    left_col = find_column(listadeprecios_df, left_col_hint)
    right_col = find_column(tarifario_df, right_col_hint)

    left = listadeprecios_df.copy()
    right = tarifario_df.copy()

    # Stable row ids for unmatched tracking
    left_row_id_col = "__row_id_left__"
    right_row_id_col = "__row_id_right__"
    left[left_row_id_col] = range(len(left))
    right[right_row_id_col] = range(len(right))

    # Exact normalized keys
    left_key_col = "__join_key_left__"
    right_key_col = "__join_key_right__"
    left[left_key_col] = left[left_col].map(normalize_text)
    right[right_key_col] = right[right_col].map(normalize_text)

    # Stage 1: Inner join on exact normalized keys
    merged_exact = left.merge(
        right,
        left_on=left_key_col,
        right_on=right_key_col,
        how="inner",
        suffixes=("_lista", "_tarifario"),
    )
    if len(merged_exact) > 0:
        # Apply dosage compatibility filter for exact matches as well
        left_text_col = left_col + "_lista" if (left_col + "_lista") in merged_exact.columns else left_col
        right_text_col = right_col + "_tarifario" if (right_col + "_tarifario") in merged_exact.columns else right_col
        ltxt_e = merged_exact[left_text_col].astype(str)
        rtxt_e = merged_exact[right_text_col].astype(str)
        compat_e = [strengths_compatible(a, b) for a, b in zip(ltxt_e, rtxt_e)]
        merged_exact = merged_exact.loc[list(compat_e)]
        if len(merged_exact) > 0:
            merged_exact["__match_type__"] = "exact"

    matched_left_ids = set(merged_exact[left_row_id_col].tolist()) if len(merged_exact) else set()
    matched_right_ids = set(merged_exact[right_row_id_col].tolist()) if len(merged_exact) else set()

    # Stage 2: Token-set join for remaining left rows
    left_token_col = "__token_key_left__"
    right_token_col = "__token_key_right__"
    left[left_token_col] = left[left_col].map(token_set_key)
    right[right_token_col] = right[right_col].map(token_set_key)

    left_remaining = left[~left[left_row_id_col].isin(matched_left_ids)].copy()

    merged_token = left_remaining.merge(
        right,
        left_on=left_token_col,
        right_on=right_token_col,
        how="inner",
        suffixes=("_lista", "_tarifario"),
    )
    if len(merged_token) > 0:
        # Dosage/unit compatibility filter for token matches
        left_text_col = left_col + "_lista" if (left_col + "_lista") in merged_token.columns else left_col
        right_text_col = right_col + "_tarifario" if (right_col + "_tarifario") in merged_token.columns else right_col
        ltxt = merged_token[left_text_col].astype(str)
        rtxt = merged_token[right_text_col].astype(str)
        compat = [strengths_compatible(a, b) for a, b in zip(ltxt, rtxt)]
        merged_token = merged_token.loc[list(compat)]
        if len(merged_token) > 0:
            merged_token["__match_type__"] = "token"

    # Combine results pre-fuzzy
    merged = pd.concat([merged_exact, merged_token], ignore_index=True, sort=False)

    # Track matched ids so far
    if len(merged_token):
        matched_left_ids.update(merged_token[left_row_id_col].tolist())
        # Allow many-to-one: do not exclude already-matched right rows from fuzzy stage

    # Stage 3: Fuzzy match on normalized strings with candidate pruning
    fuzzy_matches = []
    if fuzz is None:
        print(
            "Warning: rapidfuzz not installed; skipping fuzzy matching stage."
            " You can install with: pip install rapidfuzz",
            file=sys.stderr,
        )
    else:
        t0 = time.time()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Fuzzy stage: preparing indices...")
        # Build inverted index from tokens -> right row ids (allow reuse of right ids)
        right_remaining = right.copy()
        right_remaining["__tokens__"] = right_remaining[right_token_col].map(tokenize_from_key)
        token_to_right_ids: dict[str, Set[int]] = {}
        token_freq: dict[str, int] = {}
        for _, rrow in right_remaining.iterrows():
            rid = int(rrow[right_row_id_col])
            for tok in rrow["__tokens__"]:
                token_to_right_ids.setdefault(tok, set()).add(rid)
                token_freq[tok] = token_freq.get(tok, 0) + 1

        # Prepare quick lookups
        right_id_to_norm = {
            int(r[right_row_id_col]): str(r[right_col]) for _, r in right_remaining.iterrows()
        }

        # Iterate left unmatched
        left_remaining = left[~left[left_row_id_col].isin(matched_left_ids)].copy()
        left_remaining["__tokens__"] = left_remaining[left_token_col].map(tokenize_from_key)

        prep_secs = time.time() - t0
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] Fuzzy stage: indices ready in {prep_secs:.2f}s."
            f" Left remaining: {len(left_remaining):,}, Right remaining: {len(right_remaining):,}"
        )

        # Tunables via env vars
        score_threshold_env = os.getenv("SCORE_THRESHOLD")
        max_cand_env = os.getenv("MAX_CANDIDATES")
        min_threshold_env = os.getenv("MIN_SCORE_THRESHOLD")
        # Derive thresholds with optional overrides and minimum guard (default 60)
        score_threshold = (
            int(score_threshold_override)
            if score_threshold_override is not None
            else (int(score_threshold_env) if score_threshold_env else 95)
        )
        min_threshold = int(min_threshold_env) if min_threshold_env else 60
        score_threshold = max(min_threshold, score_threshold)
        max_candidates_per_left = (
            int(max_candidates_override)
            if max_candidates_override is not None
            else (int(max_cand_env) if max_cand_env else 200)
        )
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] Fuzzy stage: score_threshold={score_threshold},"
            f" max_candidates_per_left={max_candidates_per_left}"
        )

        # Prepare batches for parallel processing
        left_records = [
            (int(row[left_row_id_col]), str(row[left_col]), row["__tokens__"]) for _, row in left_remaining.iterrows()
        ]
        batch_size_env = os.getenv("BATCH_SIZE")
        batch_size = int(batch_size_env) if batch_size_env else 1000
        batches = [left_records[i : i + batch_size] for i in range(0, len(left_records), batch_size)]

        # Workers via env var, default to CPU count
        workers_env = os.getenv("WORKERS")
        num_workers = int(workers_env) if workers_env else os.cpu_count() or 4

        t_start = time.time()
        processed = 0
        matched_count = 0
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] Fuzzy stage: processing {len(left_records):,} left rows"
            f" in {len(batches)} batches with {num_workers} workers..."
        )

        with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            tasks = [
                executor.submit(
                    _process_left_batch,
                    batch,
                    token_to_right_ids,
                    token_freq,
                    right_id_to_norm,
                    score_threshold,
                    max_candidates_per_left,
                )
                for batch in batches
            ]
            for idx, task in enumerate(futures.as_completed(tasks), 1):
                res = task.result()
                fuzzy_matches.extend(res)
                processed += len(batches[idx - 1])
                matched_count += len(res)
                if idx % 5 == 0 or idx == len(tasks):
                    elapsed = time.time() - t_start
                    rate = processed / elapsed if elapsed > 0 else 0
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] Fuzzy progress: batches {idx}/{len(tasks)}"
                        f" processed, rows: {processed:,}, matches: {matched_count:,}, rate: {rate:.1f} rows/s"
                    )

        if fuzzy_matches:
            links = pd.DataFrame(fuzzy_matches, columns=[left_row_id_col, right_row_id_col, "__fuzzy_score__"])
            merged_fuzzy = left.merge(links, on=left_row_id_col, how="inner").merge(
                right, on=right_row_id_col, how="inner", suffixes=("_lista", "_tarifario")
            )
            merged_fuzzy["__match_type__"] = "fuzzy"
            merged = pd.concat([merged, merged_fuzzy], ignore_index=True, sort=False)
            matched_left_ids.update(links[left_row_id_col].tolist())
            matched_right_ids.update(links[right_row_id_col].tolist())
        t_total = time.time() - t_start
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] Fuzzy stage complete in {t_total:.2f}s."
            f" New matches: {len(fuzzy_matches):,}"
        )

    left_unmatched = left[~left[left_row_id_col].isin(matched_left_ids)].copy()
    # Compute matched right ids from the final merged set to determine right_unmatched
    matched_right_ids = set(merged[right_row_id_col].tolist()) if len(merged) else set()
    right_unmatched = right[~right[right_row_id_col].isin(matched_right_ids)].copy()

    return merged, left_unmatched, right_unmatched


def main() -> None:
    project_root = os.path.dirname(os.path.abspath(__file__))

    listadeprecios_xlsx = os.path.join(project_root, "listadeprecios.xlsx")
    listadeprecios_csv = os.path.join(project_root, "listadeprecios.csv")
    tarifario_xlsx = os.path.join(project_root, "tarifario_cliente.xlsx")
    tarifario_csv = os.path.join(project_root, "tarifario_cliente.csv")

    # Expected columns help header detection
    listadeprecios_df = load_dataframe(
        listadeprecios_xlsx, listadeprecios_csv, expected_cols=("Descripcion", "DESCRIPCION", "Descripción")
    )
    tarifario_df = load_dataframe(
        tarifario_xlsx, tarifario_csv, expected_cols=("PRODUCTO", "Producto")
    )

    # Iterative mode: keep lowering threshold until target match rate reached
    target_match_rate_env = os.getenv("TARGET_TARIFARIO_MATCH_RATE")
    target_rate = float(target_match_rate_env) if target_match_rate_env else None
    threshold_sequence_env = os.getenv("THRESHOLD_SEQUENCE")
    max_candidates_env = os.getenv("MAX_CANDIDATES")
    if target_rate is not None:
        seq = (
            [int(x) for x in threshold_sequence_env.split(",")] if threshold_sequence_env else [95, 92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60]
        )
        best = None
        for th in seq:
            print(f"\n[Iterative] Trying SCORE_THRESHOLD={th}...")
            merged, left_unmatched, right_unmatched = perform_join(
                listadeprecios_df,
                tarifario_df,
                left_col_hint="Descripcion",
                right_col_hint="PRODUCTO",
                score_threshold_override=th,
                max_candidates_override=(int(max_candidates_env) if max_candidates_env else None),
            )
            matched = len(tarifario_df) - len(right_unmatched)
            rate = matched / max(1, len(tarifario_df))
            print(f"[Iterative] Rate={rate*100:.2f}% ({matched}/{len(tarifario_df)})")
            best = (merged, left_unmatched, right_unmatched)
            if rate >= target_rate:
                break
        merged, left_unmatched, right_unmatched = best
    else:
        merged, left_unmatched, right_unmatched = perform_join(
            listadeprecios_df, tarifario_df, left_col_hint="Descripcion", right_col_hint="PRODUCTO"
        )

    output_dir = os.path.join(project_root, "cotizacion")
    os.makedirs(output_dir, exist_ok=True)

    merged_path = os.path.join(output_dir, "archivos_unidos.csv")
    left_unmatched_path = os.path.join(output_dir, "listadeprecios_sin_match.csv")
    right_unmatched_path = os.path.join(output_dir, "tarifario_sin_match.csv")
    master_path = os.path.join(output_dir, "master_match.csv")
    mapping_path = os.path.join(output_dir, "mapping_table.csv")

    merged.to_csv(merged_path, index=False)
    left_unmatched.to_csv(left_unmatched_path, index=False)
    right_unmatched.to_csv(right_unmatched_path, index=False)

    # Build master output with requested columns only
    # Try to find columns by case-insensitive names from both sides
    def col(df: pd.DataFrame, *names: str) -> Optional[str]:
        for n in names:
            try:
                return find_column(df, n)
            except KeyError:
                continue
        return None

    lista_cols_map = {c.lower(): c for c in listadeprecios_df.columns}
    tarif_cols_map = {c.lower(): c for c in tarifario_df.columns}

    id_col = col(tarifario_df, "ID") or lista_cols_map.get("id") or tarif_cols_map.get("id")
    plu_col = col(tarifario_df, "PLU") or lista_cols_map.get("plu") or tarif_cols_map.get("plu")
    producto_col = col(tarifario_df, "PRODUCTO") or lista_cols_map.get("producto") or tarif_cols_map.get("producto")
    descripcion_col = col(listadeprecios_df, "Descripcion", "DESCRIPCION", "Descripción") or lista_cols_map.get("descripcion") or lista_cols_map.get("descripción")
    codigo_col = col(listadeprecios_df, "CODIGO", "Codigo") or lista_cols_map.get("codigo")

    # The merged dataframe has suffixes _lista and _tarifario; map back
    columns_for_master = {}
    if id_col and id_col + "_tarifario" in merged.columns:
        columns_for_master["ID"] = id_col + "_tarifario"
    elif id_col and id_col in merged.columns:
        columns_for_master["ID"] = id_col

    if plu_col and plu_col + "_tarifario" in merged.columns:
        columns_for_master["PLU"] = plu_col + "_tarifario"
    elif plu_col and plu_col in merged.columns:
        columns_for_master["PLU"] = plu_col

    if producto_col and producto_col + "_tarifario" in merged.columns:
        columns_for_master["PRODUCTO"] = producto_col + "_tarifario"
    elif producto_col and producto_col in merged.columns:
        columns_for_master["PRODUCTO"] = producto_col

    if descripcion_col and descripcion_col + "_lista" in merged.columns:
        columns_for_master["DESCRIPCION"] = descripcion_col + "_lista"
    elif descripcion_col and descripcion_col in merged.columns:
        columns_for_master["DESCRIPCION"] = descripcion_col

    master_df = merged[[v for k, v in columns_for_master.items()]].copy()
    master_df.columns = list(columns_for_master.keys())
    master_df.to_csv(master_path, index=False)

    # Build mapping table: PRODUCTO (tarifario), DESCRIPCION & CODIGO (listadeprecios)
    mapping_columns = {}
    if producto_col and producto_col + "_tarifario" in merged.columns:
        mapping_columns["PRODUCTO"] = producto_col + "_tarifario"
    elif producto_col and producto_col in merged.columns:
        mapping_columns["PRODUCTO"] = producto_col

    if descripcion_col and descripcion_col + "_lista" in merged.columns:
        mapping_columns["DESCRIPCION"] = descripcion_col + "_lista"
    elif descripcion_col and descripcion_col in merged.columns:
        mapping_columns["DESCRIPCION"] = descripcion_col

    if codigo_col and codigo_col + "_lista" in merged.columns:
        mapping_columns["CODIGO"] = codigo_col + "_lista"
    elif codigo_col and codigo_col in merged.columns:
        mapping_columns["CODIGO"] = codigo_col

    mapping_df = merged[[v for k, v in mapping_columns.items()]].copy()
    mapping_df.columns = list(mapping_columns.keys())
    mapping_df.to_csv(mapping_path, index=False)

    print(
        "\nJoin summary:" 
        f"\n  Merged rows:        {len(merged):,}" 
        f"\n  Lista unmatched:    {len(left_unmatched):,}" 
        f"\n  Tarifario unmatched:{len(right_unmatched):,}" 
        f" ({(len(right_unmatched) / max(1, len(tarifario_df)) * 100):.2f}% of {len(tarifario_df):,})"
        f"\n  Tarifario matched:  {len(tarifario_df) - len(right_unmatched):,}" 
        f" ({((len(tarifario_df) - len(right_unmatched)) / max(1, len(tarifario_df)) * 100):.2f}% of {len(tarifario_df):,})"
        f"\n\nOutputs:" 
        f"\n  {merged_path}" 
        f"\n  {left_unmatched_path}" 
        f"\n  {right_unmatched_path}" 
        f"\n  Master: {master_path} ({len(master_df):,} rows)" 
        f"\n  Mapping: {mapping_path} ({len(mapping_df):,} rows)"
    )


if __name__ == "__main__":
    main()


