"""Link related sheets or files on a shared key, such as OrderID."""
import re

import pandas as pd
import streamlit as st


def norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def keys(series):
    """Compare keys as trimmed text, so 101, 101.0 and '101 ' match."""
    def text(v):
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return str(v).strip()
    return series.map(text, na_action="ignore").astype("object")


def suggest_key(left, right):
    """Best same-named column pair: values that identify rows and actually overlap."""
    best, score = (None, None), 0
    names = {norm(c): c for c in left.columns}
    for r in right.columns:
        l = names.get(norm(r))
        if l is None:
            continue
        a, b = keys(left[l]).dropna(), keys(right[r]).dropna()
        if a.empty or b.empty:
            continue
        unique = max(a.nunique() / len(a), b.nunique() / len(b))
        value = unique * b.isin(set(a)).mean()
        if unique > 0.9 and value > score:
            best, score = (l, r), value
    return best


def join(left, right, left_key, right_key, name, how="left"):
    """Returns (table, notes). Raises ValueError rather than multiply rows wrongly."""
    notes = []
    before = len(right)
    right = right.drop_duplicates()
    if len(right) < before:
        notes.append(f"{name}: ignored {before - len(right):,} exact duplicate rows.")
    lk, rk = keys(left[left_key]), keys(right[right_key])
    left_unique, right_unique = lk.dropna().is_unique, rk.dropna().is_unique
    if not left_unique and not right_unique:
        raise ValueError(f"{name}: the key repeats on both sides, so joining would multiply rows. "
                         "Choose a different key.")
    matched = lk.isin(set(rk.dropna()))
    if not matched.any():
        raise ValueError(f"{name}: no values match between '{left_key}' and '{right_key}'.")
    notes.append(f"{name}: {matched.sum():,} of {len(left):,} rows matched on {left_key}.")
    unmatched = int((~rk.isin(set(lk.dropna()))).sum())
    if unmatched:
        notes.append(f"{name}: {unmatched:,} of its rows have no match"
                     + (" and are left out." if how != "outer" else "."))
    if not right_unique:
        notes.append(f"{name} has several rows per key, so rows are repeated. "
                     "Totals of earlier columns will be overstated.")
    a = left.assign(_key=lk.to_numpy())
    b = right.assign(_key=rk.to_numpy()).dropna(subset=["_key"]).drop(columns=right_key)
    shared = [c for c in b.columns if c != "_key" and c in a.columns]
    b = b.rename(columns={c: f"{c} ({name})" for c in shared})
    out = a.merge(b, on="_key", how=how)
    if how == "outer":  # rows found only in the added table still need their key
        out[left_key] = out[left_key].where(out[left_key].notna(), out["_key"])
    # Drop a repeated column only if it never disagrees with the original.
    for c in shared:
        extra = f"{c} ({name})"
        both = out[c].notna() & out[extra].notna()
        if (keys(out.loc[both, c]) == keys(out.loc[both, extra])).all():
            out[c] = out[c].where(out[c].notna(), out[extra])
            out = out.drop(columns=extra)
        else:
            notes.append(f"'{c}' differs between tables, so both versions are kept.")
    return out.drop(columns="_key"), notes


def combine_ui(tables):
    """tables: {label: DataFrame}. Returns (combined table, notes, settings signature)."""
    order = sorted(tables, key=lambda n: -len(tables[n]))
    with st.sidebar.expander("Link tables", expanded=True):
        base = st.selectbox("Main table", order)
        how = {"Keep all main rows": "left", "Only matching rows": "inner", "Keep everything": "outer"}[
            st.selectbox("Rows to keep", ["Keep all main rows", "Only matching rows", "Keep everything"])]
        result, notes, settings = tables[base], [], [base, how]
        waiting = [n for n in order if n != base]
        while waiting:
            # Take whichever table can be linked now, so chains such as A-B-C work.
            name = next((n for n in waiting if suggest_key(result, tables[n])[0]), waiting[0])
            waiting.remove(name)
            right = tables[name]
            guess_left, guess_right = suggest_key(result, right)
            st.markdown(f"**{name}**")
            lcols, rcols = list(result.columns), list(right.columns)
            left_key = st.selectbox("Key in combined data", lcols, key=f"l{base}{name}",
                                    index=lcols.index(guess_left) if guess_left else None)
            right_key = st.selectbox("Matching key in this table", rcols, key=f"r{base}{name}",
                                     index=rcols.index(guess_right) if guess_right else None)
            if not left_key or not right_key:
                notes.append(f"{name} is not linked yet. Choose its key columns in the sidebar.")
                continue
            try:
                result, extra = join(result, right, left_key, right_key, name, how)
                notes += extra
                settings += [name, left_key, right_key]
            except ValueError as e:
                notes.append(str(e))
    return result, notes, "|".join(map(str, settings))
