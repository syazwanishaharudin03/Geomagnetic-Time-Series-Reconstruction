import hashlib
from pathlib import Path

# Fixed seed for reproducible artificial missing positions.
RANDOM_SEED = 42
MISSING_VALUE_MARKERS = [99999.9, 9999.99, 99.99, -99999.9, -9999.99, -99.99, 999999, -999999]
import io, time, zipfile, json
import plotly.express as px
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.interpolate import PchipInterpolator
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def maximum_absolute_error(truth, prediction):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if not truth.size or not (np.isfinite(truth) & np.isfinite(prediction)).all():
        return np.nan
    return float(np.max(np.abs(truth - prediction)))


def classification_metrics(truth, prediction, threshold):
    y, p = np.asarray(truth, float), np.asarray(prediction, float)
    valid = np.isfinite(y) & np.isfinite(p)
    result = {k: np.nan for k in ("TP", "TN", "FP", "FN", "Precision", "Recall", "F1 Score")}
    result.update({"Classification threshold": threshold, "Classification scored": int(valid.sum())})
    if not len(y) or not valid.all() or not np.isfinite(threshold):
        return result
    a, b = np.abs(y) >= threshold, np.abs(p) >= threshold
    tp, tn, fp, fn = (int(v.sum()) for v in (a & b, ~a & ~b, ~a & b, a & ~b))
    result.update(TP=tp, TN=tn, FP=fp, FN=fn, Precision=tp/(tp+fp) if tp+fp else np.nan,
                  Recall=tp/(tp+fn) if tp+fn else np.nan)
    result["F1 Score"] = 2*tp/(2*tp+fp+fn) if tp+fn else np.nan
    return result


def candidate_events(frame, threshold, gap_minutes=10):
    hits = np.flatnonzero(frame["dB_dt"].abs().to_numpy() >= threshold)
    if not len(hits): return []
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > gap_minutes+1)+1)
    return [(frame.iloc[g[0]]["Date_UTC"], frame.iloc[g[-1]]["Date_UTC"]+pd.Timedelta(minutes=1)) for g in groups]


@st.cache_data(show_spinner=False)
def discover_original_supermag_sources(project_directory, inventory_signature):
    """Find complete, distinct SuperMAG CSVs suitable for reference data."""
    del inventory_signature  # Cache key changes when the project CSV inventory changes.
    project_path = Path(project_directory)
    available = []
    rejected = []
    seen_hashes = {}
    required = {"Date_UTC", "IAGA", "dbn_nez", "dbe_nez"}

    candidate_paths = sorted(
        project_path.glob("SuperMAG_60s_custom_20240508*rev-0006*.csv"),
        key=lambda path: ("copy" in path.name.lower(), path.name.lower()),
    )
    for source_path in candidate_paths:
        if "demo" in source_path.name.lower():
            rejected.append({"Filename": source_path.name, "Reason": "Demo files are not eligible as ground truth."})
            continue
        try:
            source_df = pd.read_csv(source_path)
            missing_columns = sorted(required.difference(source_df.columns))
            if missing_columns:
                rejected.append({"Filename": source_path.name, "Reason": f"Missing required columns: {', '.join(missing_columns)}."})
                continue

            cleaned = source_df.replace(MISSING_VALUE_MARKERS, np.nan)
            component_missing = {
                component: int(pd.to_numeric(cleaned[component], errors="coerce").isna().sum())
                for component in ("dbn_nez", "dbe_nez")
            }
            if any(component_missing.values()):
                rejected.append({
                    "Filename": source_path.name,
                    "Reason": (
                        "Magnetic component gaps after placeholder cleaning "
                        f"(dbn_nez={component_missing['dbn_nez']:,}, "
                        f"dbe_nez={component_missing['dbe_nez']:,}); not complete source data."
                    ),
                })
                continue

            source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
            if source_hash in seen_hashes:
                rejected.append({
                    "Filename": source_path.name,
                    "Reason": f"Duplicate file content; using {seen_hashes[source_hash]} instead.",
                })
                continue
            seen_hashes[source_hash] = source_path.name
            stations = sorted(source_df["IAGA"].dropna().astype(str).str.strip().unique().tolist())
            available.append({
                "path": str(source_path.resolve()),
                "filename": source_path.name,
                "rows": int(len(source_df)),
                "stations": stations,
                "sha256": source_hash,
                "dbn_missing": component_missing["dbn_nez"],
                "dbe_missing": component_missing["dbe_nez"],
            })
        except Exception as exc:
            rejected.append({"Filename": source_path.name, "Reason": f"Could not inspect file ({type(exc).__name__}: {exc})."})
    return available, rejected


def impute_linear(df_missing):
    df_rec = df_missing.copy()
    values = pd.to_numeric(df_rec["dB_dt"], errors="coerce").to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values)] = np.nan
    if "Date_UTC" in df_rec.columns:
        timestamps = pd.to_datetime(df_rec["Date_UTC"], errors="coerce")
        if timestamps.notna().all() and timestamps.is_unique:
            order = np.argsort(pd.DatetimeIndex(timestamps).asi8, kind="stable")
            sorted_times = pd.DatetimeIndex(timestamps.iloc[order])
            sorted_values = pd.Series(values[order], index=sorted_times)
            interpolated = sorted_values.interpolate(method="time", limit_direction="both")
            aligned_values = np.empty(len(values), dtype=float)
            aligned_values[order] = interpolated.to_numpy(dtype=float)
            df_rec["dB_dt"] = aligned_values
            return df_rec
    # Without usable unique timestamps, use the current row order as sample time.
    df_rec["dB_dt"] = pd.Series(values, index=df_rec.index).interpolate(
        method="linear", limit_direction="both"
    )
    return df_rec

def impute_pchip(df_missing):
    df_rec = df_missing.copy()
    values = pd.to_numeric(df_rec["dB_dt"], errors="coerce").to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values)] = np.nan
    valid = np.isfinite(values)
    if valid.sum() <= 2:
        return impute_linear(df_rec)

    if "Date_UTC" in df_rec.columns:
        timestamps = pd.to_datetime(df_rec["Date_UTC"], errors="coerce")
        if timestamps.notna().all() and timestamps.is_unique:
            order = np.argsort(pd.DatetimeIndex(timestamps).asi8, kind="stable")
            sorted_times = pd.DatetimeIndex(timestamps.iloc[order])
            x = (sorted_times.asi8 - sorted_times.asi8[0]).astype(float) / 1e9
            sorted_values = values[order]
            sorted_valid = np.isfinite(sorted_values)
            pchip = PchipInterpolator(x[sorted_valid], sorted_values[sorted_valid], extrapolate=False)
            filled_sorted = sorted_values.copy()
            missing_sorted = ~sorted_valid
            filled_sorted[missing_sorted] = pchip(np.clip(x[missing_sorted], x[sorted_valid][0], x[sorted_valid][-1]))
            aligned_values = np.empty(len(values), dtype=float)
            aligned_values[order] = filled_sorted
            df_rec["dB_dt"] = aligned_values
            return df_rec

    # Fall back to sample position when timestamps are missing or duplicated.
    x = np.arange(len(values), dtype=float)
    pchip = PchipInterpolator(x[valid], values[valid], extrapolate=False)
    values[~valid] = pchip(np.clip(x[~valid], x[valid][0], x[valid][-1]))
    df_rec["dB_dt"] = values
    return df_rec

def impute_ml(frame, support_wide, method, support_rate=0.0, seed=42):
    result = frame.copy()
    y = pd.to_numeric(frame["dB_dt"], errors="coerce").to_numpy(float)
    obs = np.isfinite(y)
    if obs.all() or not obs.any():
        return result
    m = frame.reset_index(drop=True)
    x = pd.DataFrame({"time": np.arange(len(y)), "MLT_sin": np.sin(m.MLT*np.pi/12), "MLT_cos": np.cos(m.MLT*np.pi/12), "SZA": m.SZA})
    series = pd.Series(y)
    for lag in [1,2,5]:
        x[f"lag{lag}"] = series.shift(lag)
        x[f"lead{lag}"] = series.shift(-lag)
    rng = np.random.default_rng(seed+1000)
    for c in support_wide.columns:
        if c != m.IAGA.iloc[0]:
            v = support_wide[c].reindex(m.Date_UTC).to_numpy(copy=True)
            valid = np.flatnonzero(np.isfinite(v))
            v[rng.choice(valid, size=round(len(valid)*support_rate), replace=False)] = np.nan
            x[c] = v
    x = pd.concat([x,x.isna().astype(float).add_suffix("_missing")],axis=1)
    x = x.fillna(x.loc[obs].median()).fillna(0)
    if method == "Cross-Station KNN":
        z = StandardScaler().fit(x.loc[obs]).transform(x)
        model = KNeighborsRegressor(n_neighbors=min(5,int(obs.sum())),weights="distance").fit(z[obs],y[obs])
        pred = model.predict(z[~obs])
    else:
        model = XGBRegressor(n_estimators=80,max_depth=4,learning_rate=.05,n_jobs=1,random_state=seed,tree_method="hist",verbosity=0).fit(x.loc[obs],y[obs])
        pred = model.predict(x.loc[~obs])
    result.loc[~obs,"dB_dt"] = pred
    return result


def _boolean_runs(mask):
    """Return positional [start, end) spans of True values."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.r_[False, mask, False].astype(np.int8)
    changes = np.diff(padded)
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def create_spike_region_missing(df, eligible_positions, missing_rate):
    """Create a reproducible scattered mask from valid points in one region."""
    ground_truth = df.copy(deep=True)
    positions = np.unique(np.asarray(eligible_positions, dtype=int))
    positions = positions[(positions >= 0) & (positions < len(ground_truth))]
    target = pd.to_numeric(ground_truth["dB_dt"], errors="coerce").to_numpy(dtype=float)
    positions = positions[np.isfinite(target[positions])]
    eligible_count = len(positions)
    remove_count = int(round(eligible_count * float(missing_rate)))
    missing = ground_truth.copy(deep=True)
    if remove_count < 1:
        return ground_truth, missing, np.array([], dtype=int), eligible_count
    rng = np.random.default_rng(RANDOM_SEED)
    # Randomized greedy sampling prevents adjacent removed rows when possible;
    # at the available maximum rate (40%) a non-adjacent sample is feasible.
    randomized_positions = rng.permutation(positions)
    scattered = []
    selected = set()
    for position in randomized_positions:
        position = int(position)
        if position - 1 not in selected and position + 1 not in selected:
            scattered.append(position)
            selected.add(position)
            if len(scattered) == remove_count:
                break
    if len(scattered) < remove_count:
        remaining = [int(position) for position in randomized_positions if int(position) not in selected]
        scattered.extend(remaining[:remove_count - len(scattered)])
    removed = np.sort(np.asarray(scattered, dtype=int))
    missing.loc[missing.index[removed], "dB_dt"] = np.nan
    return ground_truth, missing, removed, eligible_count


st.set_page_config(page_title="Automated Dashboard for Time-Series Data Reconstruction", page_icon="🌍", layout="wide", initial_sidebar_state="collapsed")
BG="#F7F9FE"; PANEL="#FFFFFF"; CARD="#FFFFFF"; BORDER="#DFE6F1"; TEXT="#25395C"; MUTED="#68758D"; NAVY="#263858"
BLUE="#5277B8"; BLUE2="#5277B8"; CYAN="#77BDEB"; TEAL="#62BDA0"; GREEN="#62B58D"; YELLOW="#E9B95D"; RED="#D97786"; PURPLE="#957DC7"
ORIGINAL="#5277B8"; MISSING="#D97786"; IMPUTED="#62BDA0"; RECON="#4C9A78"; REMOVED="#D89A35"
st.markdown("""
<style>
:root{--page:#F7F9FE;--surface:#FFFFFF;--pink:#FFF5F7;--blue-soft:#E8F5FF;--mint:#E8FAF1;--butter:#FFF2D9;--lavender:#F0EAFE;--ink:#263858;--muted:#68758D;--line:#DFE6F1;--accent:#6686BE}
.stApp{background:var(--page);color:var(--ink)}
header[data-testid="stHeader"]{background:rgba(247,249,254,.96);border-bottom:1px solid #E8EDF5}
.block-container{max-width:100%;padding-left:3vw;padding-right:3vw;padding-top:2.8rem;padding-bottom:2rem}
section[data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid var(--line);box-shadow:2px 0 12px rgba(38,56,88,.035)}
section[data-testid="stSidebar"] *{color:var(--ink)!important}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]{font-size:.92rem}
.app-brand{display:flex;align-items:center;gap:.62rem;padding:.35rem .25rem .85rem;border-bottom:1px solid #E5EBF5;margin-bottom:.55rem}
.app-brand-icon{width:2.35rem;height:2.35rem;border-radius:12px;background:#E8F5FF;display:flex;align-items:center;justify-content:center;font-size:1.4rem}
.app-brand-name{font-size:1.08rem;font-weight:900;line-height:1.2;color:#263858}
.app-brand-sub{font-size:.73rem;color:#68758D;margin-top:.16rem}
section[data-testid="stSidebar"] .side-heading{margin:.7rem 0 .35rem;padding:.42rem .55rem;border-left:3px solid #9DB9E7;border-radius:8px;background:#F2F6FD;color:#344B70!important;font-size:.84rem;font-weight:850;line-height:1.25}
section[data-testid="stSidebar"] .side-heading::first-letter{display:inline-block;min-width:1.15rem;margin-right:.25rem;padding:.06rem;border-radius:50%;background:#E2EBFC;color:#5B74B0!important;text-align:center}
section[data-testid="stSidebar"] .sidebar-title{color:#263858!important;font-size:1.15rem;font-weight:900;margin-top:.65rem}
section[data-testid="stSidebar"] .sidebar-subtitle{color:#68758D!important;font-size:.82rem;margin:.12rem 0 .5rem}
section[data-testid="stSidebar"] [data-testid="stFileUploader"]{background:#F8FBFF;border-color:#B9D5EF}
section[data-testid="stSidebar"] [data-testid="stRadio"] label,section[data-testid="stSidebar"] [data-testid="stCheckbox"] label{font-size:.84rem}
section[data-testid="stSidebar"] .stButton>button{background:#7666D8;border-color:#7666D8;border-radius:12px;box-shadow:0 3px 8px rgba(118,102,216,.16);font-size:.9rem;color:#FFFFFF!important}
section[data-testid="stSidebar"] .stButton>button *{color:#FFFFFF!important}
section[data-testid="stSidebar"] .stButton>button:hover{background:#6556C5;border-color:#6556C5}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:var(--ink)}
.stApp p,.stApp label,.stApp [data-testid="stCaptionContainer"]{color:var(--muted)}
div[data-baseweb="select"]>div{background:#FFFFFF;border:1px solid #D5DEEB;border-radius:10px}
div[data-baseweb="select"] span{color:var(--ink)}
.stRadio label,.stCheckbox label{color:var(--ink)!important}
.stButton>button{background:#6686BE;color:#FFFFFF;border:1px solid #6686BE;border-radius:10px;font-weight:750;min-height:2.65rem;transition:background .15s ease}
.stButton>button:hover{background:#5576B0;color:#FFFFFF;border-color:#5576B0}
.stDownloadButton>button{background:#62A889;color:#FFFFFF;border:1px solid #62A889;border-radius:10px;font-weight:750}
.stDownloadButton>button:hover{background:#4D9676;color:#FFFFFF;border-color:#4D9676}
section[data-testid="stFileUploader"]{background:#FFFFFF;border:1px dashed #A8C9E2;border-radius:12px;padding:.65rem}
.metric-card,.panel-card,.panel,.card,.metric-box{background:#FFFFFF!important;color:var(--ink)!important;border:1px solid var(--line)!important;border-radius:14px;box-shadow:0 3px 12px rgba(38,56,88,.045)}
.panel-card,.panel{padding:1.05rem;margin:.85rem 0}.panel-title,.panel h3,.card-title{color:var(--ink)!important}
.summary-overall{background:#FFFAF0!important;border-color:#F2E2C3!important}
.summary-patterns{background:#F7F4FF!important;border-color:#E5DDF7!important}
.summary-metadata{background:#F1F8FF!important;border-color:#D9E9F6!important}
.metric-label,.metric-sub,.small-muted,.card-sub,.sub-graph-label,.hero-sub,.sub{color:var(--muted)!important}
.metric-value,.card-value,.sub-graph-value,.hero-title,.big-title{color:var(--ink)!important}
.info-box,.info{background:var(--blue-soft);border:1px solid #D2EAFB;color:#355574!important;border-radius:11px;padding:.85rem}
.warn{background:var(--butter);border:1px solid #F1DDB6;color:#745721!important;border-radius:11px;padding:.85rem}
.ok{background:var(--mint);border:1px solid #D2EFDF;color:#356A50!important;border-radius:11px;padding:.85rem}
.custom-table-wrap{background:#FFFFFF;border:1px solid var(--line);border-radius:11px;overflow-x:auto}.custom-table{color:var(--ink)!important}
.custom-table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
.custom-table th{background:var(--blue-soft);color:var(--ink)!important;text-align:left;white-space:nowrap;padding:.58rem .62rem;font-size:.8rem}.custom-table td{color:#3D4E69!important;border-bottom:1px solid #E8EDF5;padding:.52rem .62rem;font-size:.82rem;vertical-align:middle}.custom-table tbody tr:nth-child(even){background:#FAFBFE}.custom-table tbody tr:hover{background:#F1F6FD}
.sub-graph-card{background:#FFFFFF;border-color:var(--line);box-shadow:0 3px 10px rgba(38,56,88,.04)}
.progress-wrap{background:#FFFFFF;border:1px solid var(--line);border-radius:11px}.progress-label{color:#3D4E69!important}.progress-text{color:var(--ink)!important}
.metric-card{box-sizing:border-box;padding:.95rem;min-height:88px}
.metric-row{display:flex;gap:.8rem;align-items:center}
.metric-icon{width:44px;height:44px;flex:0 0 44px;border-radius:13px;display:flex;align-items:center;justify-content:center;font-size:1.45rem;background:var(--blue-soft)}
.metric-label,.card-label{font-size:.82rem;font-weight:800;color:var(--muted)!important}
.metric-value{font-size:1.5rem;font-weight:900;color:var(--ink)!important}
.metric-sub,.card-sub{font-size:.8rem;margin-top:.35rem;color:var(--muted)!important}
.sidebar-title{font-size:1.3rem;font-weight:900;color:var(--ink)}
.badge{display:inline-block;padding:.2rem .5rem;border-radius:7px;font-weight:800;font-size:.8rem}
.badge-blue,.badge-method{background:var(--blue-soft);color:#365A83!important}
.badge-green,.badge-mcar{background:var(--mint);color:#356A50!important}
.badge-yellow,.badge-mar{background:var(--butter);color:#745721!important}
.badge-red,.badge-mnar{background:var(--pink);color:#914E5C!important}
.progress-track{height:12px;background:#EEF2F8;border-radius:999px;overflow:hidden}
.progress-fill-red{height:100%;background:#D98794;border-radius:999px}
.progress-fill-green{height:100%;background:#65B58E;border-radius:999px}
.hero-gradient,.grad{color:#5576A7!important;background:none;-webkit-text-fill-color:currentColor}
.hero{padding:.35rem 0 1.05rem}
.hero-title{font-size:2.05rem;font-weight:900;line-height:1.15;letter-spacing:-.025em}
.hero-sub{font-size:.96rem;line-height:1.5;margin-top:.45rem;max-width:920px}
.comparison-heading{display:flex;align-items:center;justify-content:space-between;gap:.75rem;flex-wrap:wrap;padding:.78rem .9rem;background:#FFFFFF;border:1px solid #DCE5F3;border-radius:14px 14px 0 0;margin-top:.9rem}
.comparison-title{display:flex;align-items:center;gap:.55rem;color:#344D83;font-size:1.2rem;font-weight:900}
.comparison-title-icon{width:2rem;height:2rem;display:inline-flex;align-items:center;justify-content:center;border-radius:9px;background:#F0EAFE;font-size:1.1rem}
.experiment-pill{display:inline-block;padding:.42rem .7rem;border-radius:999px;background:#F0EAFE;color:#594B99;font-size:.82rem;font-weight:800}
[data-testid="stCaptionContainer"]{color:var(--muted)}
[data-testid="stAlert"]{border-radius:11px}
@media(max-width:700px){.block-container{padding-left:1rem!important;padding-right:1rem!important}.sub-graph-metric-container{flex-direction:column}}
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]{display:none!important}
.stButton>button[kind="primary"],.stButton>button[kind="primary"] *{background:#174A78;color:white!important}
.research-hero{background:linear-gradient(110deg,#102B43,#185B68);color:white;padding:1.5rem 2rem;border-radius:16px;margin-bottom:1rem}.research-hero h1{color:white!important;font-size:2.2rem;margin:0}.research-hero p{color:#D2E4F6!important;margin:.4rem 0}.research-section{background:#E8F2F5;color:#153D50;padding:.85rem 1.2rem;border-left:4px solid #168A89;border-radius:8px;margin:1.4rem 0 .7rem;font-size:1.25rem;font-weight:700}
</style>""",unsafe_allow_html=True)


def render_developer_dashboard():
    # COLORS
    # ============================================================
    BG = "#F7F9FE"
    BG2 = "#E8F5FF"
    SIDEBAR = "#FFFFFF"
    CARD = "#FFFFFF"
    CARD2 = "#F8FAFC"
    BORDER = "#DFE6F1"

    TEXT = "#345792"
    MUTED = "#68758D"
    BLUE = "#6686BE"
    BLUE2 = "#6686BE"
    GREEN = "#62A889"
    YELLOW = "#D89A35"
    RED = "#D97786"
    PURPLE = "#957DC7"
    CYAN = "#77AFCF"

    ORIGINAL = "#5277B8"
    MISSING = "#D97786"
    IMPUTED = "#62A889"
    REMOVED = "#D89A35"

    # Keep Developer Dashboard cards aligned with the shared light pastel theme.
    st.markdown("""
    <style>
    :root{color-scheme:light}
    html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#F7F9FE!important;color:#263858!important;color-scheme:light}
    .block-container{max-width:98%;padding-top:1.35rem;padding-bottom:2rem}
    .dev-kpi-card{box-sizing:border-box;min-height:88px;height:100%;padding:.95rem 1.05rem;background:#FFFFFF;border:1px solid #DFE6F1;border-left:4px solid var(--kpi-accent);border-radius:13px;box-shadow:0 3px 12px rgba(38,56,88,.045);display:flex;flex-direction:column;justify-content:center;gap:.3rem;overflow-wrap:anywhere}
    .dev-kpi-label{color:#68758D;font-size:.82rem;font-weight:800;letter-spacing:.025em;line-height:1.25}
    .dev-kpi-value{color:#263858;font-size:1.45rem;font-weight:900;line-height:1.25;font-variant-numeric:tabular-nums}
    .dev-kpi-sub{color:#68758D;font-size:.75rem;line-height:1.25}
    .stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stCaptionContainer"]{color:#263858}
    .stApp [data-testid="stCaptionContainer"]{color:#596982!important}
    .stApp [data-testid="stExpander"]{background:#FFFFFF!important;border:1px solid #D9E2EF!important;border-radius:12px!important;color:#263858!important}
    .stApp [data-testid="stExpander"] details{background:#FFFFFF!important;border-radius:12px!important}
    .stApp [data-testid="stExpander"] details>summary{background:#EAF3FF!important;color:#263858!important;border-radius:11px!important}
    .stApp [data-testid="stExpander"] details>summary *{color:#263858!important}
    .stApp [data-testid="stExpander"] details[open]>summary{border-bottom:1px solid #D9E2EF!important;border-radius:11px 11px 0 0!important}
    .stApp [data-testid="stExpander"] details>div,.stApp [data-testid="stExpander"] details>div>div{background:#FFFFFF!important;color:#263858!important}
    .stApp [data-testid="stExpander"] [data-testid="stExpanderDetails"]{background:#FFFFFF!important;color:#263858!important}
    .stApp [data-testid="stDataFrame"],.stApp [data-testid="stTable"]{background:#FFFFFF!important;border:1px solid #DFE6F1!important;border-radius:10px!important;color:#263858!important}
    .stApp [data-testid="stDataFrame"] canvas{background:#FFFFFF}
    .stApp [data-testid="stTable"] th{background:#E8F5FF!important;color:#263858!important}
    .stApp [data-testid="stTable"] td{background:#FFFFFF!important;color:#263858!important;border-color:#DFE6F1!important}
    .stApp [data-testid="stPlotlyChart"],.stApp .js-plotly-plot{background:#FFFFFF!important}
    .stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stWidgetLabel"] *{color:#263858!important}
    .stApp [data-testid="stRadio"] label,.stApp [data-testid="stCheckbox"] label{color:#263858!important}
    .stApp [data-testid="stRadio"] input,.stApp [data-testid="stCheckbox"] input{accent-color:#4267A9}
    .stApp [data-baseweb="select"]>div{background:#FFFFFF!important;border:1px solid #C8D4E5!important;color:#263858!important}
    .stApp [data-baseweb="select"] input,.stApp [data-baseweb="select"] span,.stApp [data-baseweb="select"] div{color:#263858!important;-webkit-text-fill-color:#263858!important}
    [data-baseweb="popover"],[data-baseweb="popover"]>div,[role="listbox"],[role="option"]{background:#FFFFFF!important;color:#263858!important}
    [role="option"]:hover,[role="option"][aria-selected="true"]{background:#E8F5FF!important;color:#263858!important}
    [data-testid="stAppViewContainer"] .stButton>button{background:#4267A9!important;border:1px solid #4267A9!important;color:#FFFFFF!important;border-radius:10px;font-weight:800}
    [data-testid="stAppViewContainer"] .stButton>button *{color:#FFFFFF!important}
    [data-testid="stAppViewContainer"] .stButton>button:hover{background:#35588F!important;border-color:#35588F!important}
    [data-testid="stAppViewContainer"] .stDownloadButton>button{background:#6655B8!important;border:1px solid #6655B8!important;color:#FFFFFF!important;border-radius:10px;font-weight:800}
    [data-testid="stAppViewContainer"] .stDownloadButton>button *{color:#FFFFFF!important}
    [data-testid="stAppViewContainer"] .stDownloadButton>button:hover{background:#52439D!important;border-color:#52439D!important}
    .stApp [data-testid="stAlert"]{background:#EAF3FF!important;border:1px solid #D2E3F5!important;color:#263858!important}
    .stApp [data-testid="stAlert"] *{color:#263858!important}
    .stApp [data-testid="stFileUploaderDropzone"]{background:#F8FBFF!important;border:1px dashed #A8C9E2!important;color:#263858!important}
    .stApp [data-testid="stFileUploaderDropzone"] *{color:#263858!important}
    .stApp [data-testid="stFileUploaderFile"]{background:#F8FBFF!important;color:#263858!important}
    .stApp [data-testid="stFileUploaderFile"] *{color:#263858!important}
    .stApp .panel-card,.stApp .panel,.stApp .metric-card,.stApp .dev-kpi-card{color:#263858!important}
    @media(max-width:700px){.dev-kpi-card{min-height:96px;padding:.85rem}.dev-kpi-value{font-size:1.3rem}}
    section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]{display:none!important}
.stButton>button[kind="primary"],.stButton>button[kind="primary"] *{background:#174A78;color:white!important}
.research-hero{background:linear-gradient(110deg,#102B43,#185B68);color:white;padding:1.5rem 2rem;border-radius:16px;margin-bottom:1rem}.research-hero h1{color:white!important;font-size:2.2rem;margin:0}.research-hero p{color:#D2E4F6!important;margin:.4rem 0}.research-section{background:#E8F2F5;color:#153D50;padding:.85rem 1.2rem;border-left:4px solid #168A89;border-radius:8px;margin:1.4rem 0 .7rem;font-size:1.25rem;font-weight:700}
</style>
    """, unsafe_allow_html=True)

    # ============================================================
    # CSS CUSTOM DESIGN
    # ============================================================


    # ============================================================
    # UI HELPERS
    # ============================================================
    def metric_card(icon, label, value, sub="", border_color="#26364F"):
        metric_tints = {
            BLUE: "#F0F6FF",
            GREEN: "#F0F9F3",
            YELLOW: "#FFF8EC",
            PURPLE: "#F6F2FE",
            CYAN: "#F0F8FD",
            RED: "#FFF3F5",
        }
        card_tint = metric_tints.get(border_color, "#FFFFFF")
        st.markdown(
            f"""
            <div class="metric-card" style="background:{card_tint}!important;border-color:{border_color}!important;border-top:3px solid {border_color}!important;">
                <div class="metric-row">
                    <div class="metric-icon" style="background:#FFFFFF;color:{border_color};">{icon}</div>
                    <div>
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                </div>
                <div class="metric-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    def metric_kpi(label, value, accent, description="held-out points"):
        kpi_tints = {CYAN: "#F0F8FD", PURPLE: "#F6F2FE", GREEN: "#F0F9F3"}
        card_tint = kpi_tints.get(accent, "#FFFFFF")
        st.markdown(
            f"""
            <div class="dev-kpi-card" style="--kpi-accent:{accent};background:{card_tint}!important;">
                <div class="dev-kpi-label">{label}</div>
                <div class="dev-kpi-value">{value}</div>
                <div class="dev-kpi-sub">{description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    def panel_start(title):
        summary_class = "summary-metadata" if "Simulation Metadata" in title else ""
        st.markdown(f"<div class='panel-card {summary_class}'><div class='panel-title'>{title}</div>", unsafe_allow_html=True)

    def panel_end():
        st.markdown("</div>", unsafe_allow_html=True)

    def fmt_num(x, decimals=6):
        if pd.isna(x): return "-"
        try: return f"{float(x):.{decimals}f}"
        except Exception: return str(x)

    def format_badge(value):
        value = str(value)
        if value == "MAR": return "<span class='badge-mar'>MAR</span>"
        if value == "MCAR": return "<span class='badge-mcar'>MCAR</span>"
        if value == "MNAR": return "<span class='badge-mnar'>MNAR</span>"
        return f"<span class='badge-method'>{value}</span>"

    def html_table(df, numeric_cols=None, highlight_min_col=None, badge_cols=None, max_rows=None, highlight_max_col=None, highlight_min_group_col=None, highlight_tolerance=1e-6, highlight_row_col=None, highlight_row_indices=None, highlight_metric_directions=None, highlight_metric_group_col=None):
        if df is None or df.empty:
            st.markdown("<div class='info-box'>No data available.</div>", unsafe_allow_html=True)
            return

        show_df = df.copy()
        if max_rows is not None: show_df = show_df.head(max_rows)

        numeric_cols = numeric_cols or []
        badge_cols = badge_cols or []
        highlight_row_indices = set() if highlight_row_indices is None else set(highlight_row_indices)
        min_value = None
        min_values_by_group = {}

        if highlight_min_col and highlight_min_col in show_df.columns:
            numeric_values = pd.to_numeric(show_df[highlight_min_col], errors="coerce")
            numeric_values = numeric_values.where(np.isfinite(numeric_values))
            if highlight_min_group_col and highlight_min_group_col in show_df.columns:
                min_values_by_group = numeric_values.groupby(show_df[highlight_min_group_col]).min().to_dict()
            else:
                min_value = numeric_values.min()
        max_value = None
        if highlight_max_col and highlight_max_col in show_df.columns:
            max_value = pd.to_numeric(show_df[highlight_max_col], errors="coerce").max()
        metric_best_values = {}
        for col, direction in (highlight_metric_directions or {}).items():
            if col not in show_df.columns or direction not in {"min", "max"}:
                continue
            values = pd.to_numeric(show_df[col], errors="coerce")
            values = values.where(np.isfinite(values))
            if highlight_metric_group_col and highlight_metric_group_col in show_df.columns:
                grouped = values.groupby(show_df[highlight_metric_group_col])
                best_values = grouped.min() if direction == "min" else grouped.max()
                metric_best_values[col] = best_values.to_dict()
            else:
                metric_best_values[col] = values.min() if direction == "min" else values.max()

        html = "<div class='custom-table-wrap'><table class='custom-table'><thead><tr>"
        for col in show_df.columns: html += f"<th>{col}</th>"
        html += "</tr></thead><tbody>"

        for _, row in show_df.iterrows():
            html += "<tr>"
            row_is_minimum = False
            row_is_minimum = row_is_minimum or _ in highlight_row_indices
            if highlight_row_col and highlight_row_col in show_df.columns:
                row_is_minimum = row[highlight_row_col] == "BEST METHOD"
            if highlight_min_col in show_df.columns:
                try:
                    row_value = float(pd.to_numeric(pd.Series([row[highlight_min_col]]), errors="coerce").iloc[0])
                    row_min = min_values_by_group.get(row[highlight_min_group_col]) if highlight_min_group_col and highlight_min_group_col in show_df.columns else min_value
                    row_is_minimum = row_min is not None and pd.notna(row_min) and np.isfinite(row_value) and abs(row_value - float(row_min)) <= highlight_tolerance
                except Exception: pass
            for col in show_df.columns:
                val = row[col]
                if col in badge_cols: txt = format_badge(val)
                elif col in numeric_cols and pd.notna(val):
                    if col in ["Removed Points", "Total Points", "Valid dB/dt Points", "Actual Missing Points", "Best RMSE", "Seed", "Finite Estimates", "Unfilled Points", "Scored Points"]:
                        if col == "Best RMSE": txt = fmt_num(val, 6)
                        else: txt = f"{int(round(float(val))):,}"
                    elif col in ["Actual Missing %"]: txt = fmt_num(val, 4)
                    else: txt = fmt_num(val, 6)
                elif pd.isna(val): txt = "-"
                else: txt = str(val)

                style = ""
                if row_is_minimum:
                    style = "color:#4C8067 !important; font-weight:900; background:#E8FAF1;"
                if highlight_min_col == col or highlight_max_col == col:
                    try:
                        numeric_val = float(val)
                        group_min = min_values_by_group.get(row[highlight_min_group_col]) if highlight_min_group_col and highlight_min_group_col in show_df.columns else min_value
                        if highlight_min_col == col and group_min is not None and pd.notna(group_min) and np.isfinite(numeric_val) and abs(numeric_val - float(group_min)) <= highlight_tolerance:
                            style = "color:#4C8067 !important; font-weight:900; background:#E8FAF1;"
                        if highlight_max_col == col and max_value is not None and np.isfinite(numeric_val) and abs(numeric_val - float(max_value)) <= highlight_tolerance:
                            style = "color:#4C8067 !important; font-weight:900; background:#E8FAF1;"
                    except Exception: pass
                if col in metric_best_values:
                    try:
                        numeric_val = float(pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0])
                        group_value = (
                            row[highlight_metric_group_col]
                            if highlight_metric_group_col and highlight_metric_group_col in show_df.columns
                            else None
                        )
                        best_values = metric_best_values[col]
                        best_value = best_values.get(group_value) if isinstance(best_values, dict) else best_values
                        if best_value is not None and pd.notna(best_value) and np.isfinite(numeric_val):
                            if abs(numeric_val - float(best_value)) <= highlight_tolerance:
                                style = "color:#4C8067 !important; font-weight:900; background:#E8FAF1;"
                    except (TypeError, ValueError):
                        pass

                html += f"<td style='{style}'>{txt}</td>"
            html += "</tr>"
        html += "</tbody></table></div>"
        st.markdown(html, unsafe_allow_html=True)

    # ============================================================
    # DATA PREPROCESSING FUNCTIONS
    # ============================================================
    def clean_missing_values(df):
        return df.replace(MISSING_VALUE_MARKERS, np.nan)

    def prepare_data(df):
        df = clean_missing_values(df).copy()
        if "Date_UTC" in df.columns:
            df["Date_UTC"] = pd.to_datetime(df["Date_UTC"], errors="coerce")

        for col in df.columns:
            if col not in ["Date_UTC", "IAGA"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if "dbn_nez" in df.columns and "dbe_nez" in df.columns:
            df["B_horizontal"] = np.hypot(df["dbn_nez"], df["dbe_nez"])

        if "B_horizontal" in df.columns and "IAGA" in df.columns:
            if "Date_UTC" in df.columns:
                df["_source_order"] = np.arange(len(df))
                df = df.sort_values(["IAGA", "Date_UTC", "_source_order"], kind="stable")
                df = df.drop(columns="_source_order")
            else: df = df.sort_values(["IAGA"])
            df["dB_dt"] = df.groupby("IAGA")["B_horizontal"].diff() / 60
        return df

    def exclude_first_station_derivative_rows(df_station):
        """Return the chronological analysis basis without each station's undefined first diff row."""
        ordered = df_station.copy()
        if "Date_UTC" in ordered.columns:
            ordered = ordered.sort_values("Date_UTC", kind="stable")
        if "IAGA" in ordered.columns and not ordered.empty:
            first_rows = ordered.groupby("IAGA", sort=False, dropna=False).head(1).index
            ordered = ordered.drop(index=first_rows)
        elif not ordered.empty:
            ordered = ordered.iloc[1:]
        return ordered.reset_index(drop=True)

    def station_summary(df):
        rows = []
        for station, group in df.groupby("IAGA"):
            total = len(group)
            valid = group["dB_dt"].notna().sum() if "dB_dt" in group.columns else 0
            miss = total - valid
            miss_pct = (miss / total * 100) if total > 0 else np.nan
            rows.append({
                "Station": station,
                "Total Points": total,
                "Valid dB/dt Points": int(valid),
                "Actual Missing Points": int(miss),
                "Actual Missing %": miss_pct
            })
        return pd.DataFrame(rows).sort_values("Actual Missing %")

    # ============================================================
    # SCIENTIFIC ARTIFICIAL MISSING PATTERN GENERATOR
    # ============================================================
    def create_artificial_missing(df_station, missing_type, missing_rate):
        df_missing = df_station.copy()
        target_col = "dB_dt"

        valid_index = df_missing[df_missing[target_col].notna()].index.to_numpy()
        n_valid = len(valid_index)
        # Requested rate is relative to all rows; removal is capped by valid
        # ground-truth values and by the pattern's eligible candidate pool.
        requested_count = int(round(len(df_missing) * missing_rate))
        n_remove = min(requested_count, n_valid)
        rng = np.random.default_rng(RANDOM_SEED)

        if n_remove < 1:
            return df_missing, [], {
                "Basis": "No valid points to remove",
                "Covariate": "-",
                "Threshold Percentile": "-",
                "Threshold": "-",
                "Target Points": n_remove,
                "Requested Target Points": requested_count,
                "Removed Points": 0,
                "Valid Points Before Removal": n_valid,
                "Requested Missing Rate (%)": missing_rate * 100,
                "Achieved Missing Rate (%)": 0.0,
                "Dataset Rows": len(df_missing),
            }

        meta = {"Basis": "-", "Threshold": "-", "Valid Points Before Removal": n_valid}

        if missing_type == "MCAR":
            remove_index = rng.choice(valid_index, size=n_remove, replace=False)
            meta["Basis"] = "Pure completely random observation selection"
            meta["Threshold"] = "Not applicable"

        elif missing_type == "MAR":
            candidate = df_missing.loc[valid_index].copy()
            candidate_idx = np.array([], dtype=int)
            selected_covariate = None
            selected_percentile = None
            threshold = None

            # Preserve the existing upper-quartile candidate pool when it can
            # supply the requested count. Only broaden it when that pool is too
            # small; selection remains conditioned on an observed covariate.
            for covariate in ["MLT", "SZA"]:
                if covariate not in candidate.columns or candidate[covariate].notna().sum() <= 10:
                    continue

                observed_covariate = candidate[covariate].dropna()
                for percentile in [0.75, 0.50]:
                    threshold = observed_covariate.quantile(percentile)
                    eligible = candidate[candidate[covariate] >= threshold]
                    candidate_idx = eligible.index.to_numpy()
                    if len(candidate_idx) >= n_remove:
                        selected_covariate = covariate
                        selected_percentile = int(percentile * 100)
                        break
                if selected_covariate is not None:
                    break

            if selected_covariate is not None:
                meta["Basis"] = f"High {selected_covariate} Candidate Pool + Random Sampling"
                meta["Covariate"] = selected_covariate
                meta["Threshold Percentile"] = selected_percentile
                meta["Threshold"] = f"{selected_covariate} ≥ {threshold:.3f} (≥ {selected_percentile}th percentile)"
            else:
                # Keep the existing structured time-region fallback only when
                # it can supply the full target. Otherwise leave the pattern
                # ungenerated and report the shortfall; never switch to MCAR.
                start = int(n_valid * 0.50)
                end = int(n_valid * 0.90)
                time_candidate_idx = valid_index[start:end]
                if len(time_candidate_idx) >= n_remove:
                    candidate_idx = time_candidate_idx
                    meta["Basis"] = "Time-region Candidate Pool + Random Sampling"
                    meta["Covariate"] = "Time / row position"
                else:
                    candidate_idx = np.array([], dtype=int)
                    meta["Basis"] = "No eligible covariate or time-region pool can meet the target"
                    meta["Covariate"] = "-"
                meta["Threshold Percentile"] = "-"
                meta["Threshold"] = (
                    "Middle-late time region (50th–90th percentile)"
                    if len(time_candidate_idx) >= n_remove
                    else f"Time-region pool has {len(time_candidate_idx):,} of {n_remove:,} required candidates"
                )

            actual_remove = min(n_remove, len(candidate_idx))
            remove_index = rng.choice(candidate_idx, size=actual_remove, replace=False)

        elif missing_type == "MNAR":
            candidate = df_missing.loc[valid_index].copy()
            abs_signal = candidate[target_col].abs()
            threshold = abs_signal.quantile(0.90)
            filtered_candidates = candidate[abs_signal >= threshold]
            candidate_idx = filtered_candidates.index.to_numpy()
            meta["Basis"] = "Extreme |dB/dt| Peak Candidate Pool + Random Sampling"
            meta["Threshold"] = f"|dB/dt| ≥ {threshold:.6f}"

            if len(candidate_idx) < n_remove:
                candidate_idx = candidate.assign(ext_score=abs_signal).sort_values("ext_score", ascending=False).head(n_remove*2).index.to_numpy()
                meta["Threshold"] = f"Top {len(candidate_idx):,} absolute values; minimum |dB/dt| = {abs_signal.loc[candidate_idx].min():.6f}"
            meta["Candidate Points"] = len(candidate_idx)

            actual_remove = min(n_remove, len(candidate_idx))
            remove_index = rng.choice(candidate_idx, size=actual_remove, replace=False)
        else:
            remove_index = []
            meta["Basis"] = "Unknown pattern"
            meta["Threshold"] = "-"

        df_missing.loc[remove_index, target_col] = np.nan
        meta["Target Points"] = n_remove
        meta["Requested Target Points"] = requested_count
        meta["Removed Points"] = len(remove_index)
        meta["Valid Points Before Removal"] = n_valid
        meta["Requested Missing Rate (%)"] = missing_rate * 100
        meta["Dataset Rows"] = len(df_missing)
        meta["Achieved Missing Rate (%)"] = (len(remove_index) / len(df_missing) * 100) if len(df_missing) else 0.0
        meta["Artificial Missing Rate"] = missing_rate * 100
        return df_missing, sorted(remove_index), meta

    # ============================================================
    # SCIENTIFIC IMPUTATION METHODS
    # ============================================================
    METHODS = {
        "Linear Interpolation": impute_linear,
        "PCHIP": impute_pchip,
        "Cross-Station KNN": lambda frame: impute_ml(frame, support_wide, "Cross-Station KNN", support_rate),
        "XGBoost": lambda frame: impute_ml(frame, support_wide, "XGBoost", support_rate),
    }

    # ============================================================
    # EVALUATION ENGINE
    # ============================================================
    def calculate_metrics(y_true, y_pred):
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        valid = np.isfinite(y_t) & np.isfinite(y_p)
        if not valid.any():
            return np.nan, np.nan, np.nan
        mae = mean_absolute_error(y_t[valid], y_p[valid])
        mse = mean_squared_error(y_t[valid], y_p[valid])
        return mae, mse, np.sqrt(mse)

    # ============================================================
    # SIMULATION ENGINE
    # ============================================================
    def temporal_metrics(reference, reconstructed, removed_index):
        # Evaluate only hidden values and consecutive pairs touching a hidden value.
        ordered = reference.sort_values("Date_UTC")
        y = ordered["dB_dt"].to_numpy(float)
        pred = reconstructed.loc[ordered.index, "dB_dt"].to_numpy(float)
        hidden = ordered.index.isin(removed_index)
        valid = np.isfinite(y) & np.isfinite(pred)
        r = np.nan
        if hidden.sum() >= 2 and valid[hidden].all():
            a, b = y[hidden], pred[hidden]
            if np.ptp(a) > 0 and np.ptp(b) > 0:
                r = float(np.corrcoef(a, b)[0, 1])
        consecutive = ordered["Date_UTC"].diff().eq(pd.Timedelta(minutes=1)).to_numpy()[1:]
        affected = consecutive & (hidden[1:] | hidden[:-1])
        scored = affected & valid[1:] & valid[:-1]
        delta = np.nan
        if affected.any() and scored.sum() == affected.sum():
            delta = float(np.sqrt(np.mean((np.diff(y)[scored] - np.diff(pred)[scored])**2)))
        return {"Pearson r": r, "Delta RMSE": delta,
                "Temporal pairs": int(affected.sum()), "Temporal pairs scored": int(scored.sum())}

    def high_activity_metrics(reference, truth, prediction, activity_threshold=None):
        truth = np.asarray(truth, dtype=float)
        prediction = np.asarray(prediction, dtype=float)
        threshold = float(basis["dB_dt"].abs().quantile(.95)) if activity_threshold is None else activity_threshold
        high = np.isfinite(truth) & (np.abs(truth) >= threshold)
        valid = high & np.isfinite(prediction)
        n = int(high.sum())
        return {"High-activity points": n, "High-activity scored": int(valid.sum()),
                "Peak RMSE": float(np.sqrt(np.mean((truth[valid]-prediction[valid])**2))) if n and valid.sum()==n else np.nan}

    def run_simulation(df_station, missing_rate):
        df_ground_truth = df_station.copy(deep=True)
        missing_types = ["MAR", "MCAR", "MNAR"]
        result_rows = []
        graph_data = {}
        sim_meta = {}
        for missing_type in missing_types:
            # One seeded mask per pattern; every method receives this exact frame.
            df_missing, removed_index, meta = create_artificial_missing(
                df_ground_truth, missing_type, missing_rate
            )
            meta = {**meta, "Seed": RANDOM_SEED}
            sim_meta[missing_type] = meta
            if not removed_index:
                continue
            for method_name, method_fn in METHODS.items():
                started = time.perf_counter()
                method_input = df_missing.drop(columns=["B_horizontal"], errors="ignore")
                prediction = method_fn(method_input.copy(deep=True))
                df_rec = df_missing.copy(deep=True)
                df_rec.loc[removed_index,"dB_dt"] = prediction.loc[removed_index,"dB_dt"]
                elapsed = time.perf_counter() - started
                y_true = df_ground_truth.loc[removed_index, "dB_dt"]
                y_pred = df_rec.loc[removed_index, "dB_dt"]
                mae, mse, rmse = calculate_metrics(y_true, y_pred)
                result_rows.append({
                    "Missing Type": missing_type,
                    "Method": method_name,
                    "MAE": mae,
                    "MSE": mse,
                    "RMSE": rmse,
                    "Max Error": maximum_absolute_error(y_true, y_pred),
                    "Execution Time (s)": elapsed,
                    "Removed Points": len(removed_index),
                    "Total Points": len(df_station),
                    "Scored Points": int((np.isfinite(y_true) & np.isfinite(y_pred)).sum()),
                    "Unfilled Points": int((~np.isfinite(y_pred)).sum()),
                    **high_activity_metrics(df_ground_truth, y_true, y_pred),
                    **temporal_metrics(df_ground_truth, df_rec, removed_index),
                    **classification_metrics(y_true, y_pred, threshold),
                })
                graph_data[(missing_type, method_name)] = {
                    "df_ground_truth": df_ground_truth,
                    "df_missing": df_missing,
                    "df_rec": df_rec,
                    "removed_index": removed_index,
                    "meta": meta,
                    "seed": RANDOM_SEED,
                    "metrics": {"mae": mae, "mse": mse, "rmse": rmse},
                    "knn_validation": prediction.attrs.get("knn_validation", []),
                }

        result_df = pd.DataFrame(result_rows)
        if not result_df.empty:
            result_df = result_df.sort_values(["RMSE", "MAE"], ascending=True, na_position="last").reset_index(drop=True)
        return result_df, graph_data, sim_meta

    # ============================================================
    # PLOTLY GRAPH CONFIGURATION
    # ============================================================
    def base_plotly_layout(fig, title, height=460, uirevision=None):
        fig.update_layout(
            title=dict(text=title, font=dict(color="#263858", size=19), x=0.02, y=0.99, yanchor="top"),
            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", template="plotly_white",
            font=dict(family="Outfit, Segoe UI, sans-serif", color="#334155", size=13), height=height,
            uirevision=uirevision,
            margin=dict(l=62, r=32, t=122, b=72),
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0,
                        font=dict(color="#35558D", size=11), bgcolor="#F7F9FE",
                        bordercolor="#DFE6F1", borderwidth=1, uirevision=uirevision),
            hovermode="x unified", hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#DFE6F1", font=dict(color="#263858"))
        )
        fig.update_xaxes(title_font=dict(color="#3D4E69", size=14), tickfont=dict(color="#68758D", size=11), gridcolor="#E8EDF5", zerolinecolor="#D7DFEB", linecolor="#C8D2E1", showline=True, uirevision=uirevision)
        fig.update_yaxes(title_font=dict(color="#3D4E69", size=14), tickfont=dict(color="#68758D", size=11), gridcolor="#E8EDF5", zerolinecolor="#D7DFEB", linecolor="#C8D2E1", showline=True, uirevision=uirevision)
        return fig

    def reference_y_range(values):
        """Return a padded, finite-value range anchored to original reference data."""
        numeric = pd.to_numeric(pd.Series(np.asarray(values).reshape(-1)), errors="coerce").to_numpy(dtype=float)
        valid = numeric[np.isfinite(numeric)]
        if not len(valid):
            return [-1.0, 1.0]
        low, high = float(valid.min()), float(valid.max())
        span = high - low
        padding = max(span * 0.06, max(abs(low), abs(high)) * 0.025, np.finfo(float).eps * 100)
        return [low - padding, high + padding]

    def get_x(df):
        if "Date_UTC" in df.columns: return df["Date_UTC"]
        return df.index

    def artificial_gap_lengths(removed_index, total_points):
        mask = np.zeros(total_points, dtype=bool)
        if len(removed_index):
            mask[np.asarray(removed_index, dtype=int)] = True
        padded = np.r_[False, mask, False].astype(np.int8)
        changes = np.diff(padded)
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        return (ends - starts).tolist()

    def reconstruction_plot(df_station, graph_info, method_name, missing_type, zoom=False, view_window=None):
        original_reference_only = graph_info is None
        if original_reference_only:
            # This branch reads only the prepared source station. It never
            # accesses Graph 2 masks or imputer output.
            original_timestamps = pd.to_datetime(
                df_station["Date_UTC"], errors="coerce"
            ).to_numpy(copy=True)
            original_values = pd.to_numeric(
                df_station["dB_dt"], errors="coerce"
            ).to_numpy(dtype=float, copy=True)
            if len(original_timestamps) != len(original_values):
                raise ValueError("Graph 1 source timestamps and dB/dt values are not aligned.")

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=original_timestamps,
                y=original_values,
                mode="lines",
                name="Original Reference",
                connectgaps=False,
                line=dict(color="#7B61A8", width=1.8),
                hovertemplate="Original reference<br>%{x}<br>dB/dt: %{y:.6g}<extra></extra>",
            ))
            natural_missing = np.isnan(original_values)
            if natural_missing.any():
                fig.add_trace(go.Scatter(
                    x=original_timestamps[natural_missing],
                    y=np.full(int(natural_missing.sum()), 0.035),
                    yaxis="y2",
                    mode="markers",
                    name=f"Natural dB/dt gaps ({int(natural_missing.sum()):,})",
                    marker=dict(color="#C43D58", size=5, symbol="line-ns"),
                    hovertemplate="Natural dB/dt gap<br>Timestamp: %{x}<extra></extra>",
                ))
                fig.update_layout(yaxis2=dict(
                    overlaying="y", side="right", range=[0, 1], visible=False,
                    showgrid=False, zeroline=False,
                ))
            fig.update_xaxes(title_text="Time")
            fig.update_yaxes(title_text="dB/dt")
            return base_plotly_layout(
                fig,
                "Original Observed Data",
                height=540,
            )

        df_ground_truth = graph_info.get("df_ground_truth", df_station)
        df_missing = graph_info["df_missing"]
        df_rec = graph_info["df_rec"]
        removed_index = np.asarray(graph_info["removed_index"], dtype=int)

        if not df_ground_truth.index.equals(df_missing.index) or not df_ground_truth.index.equals(df_rec.index):
            raise ValueError("Graph 2 original, available, and reconstructed indices do not align.")
        if "Date_UTC" in df_ground_truth.columns:
            reference_times = pd.to_datetime(df_ground_truth["Date_UTC"], errors="coerce")
            for frame_name, frame in (("available", df_missing), ("reconstructed", df_rec)):
                if "Date_UTC" not in frame.columns or not reference_times.equals(
                    pd.to_datetime(frame["Date_UTC"], errors="coerce")
                ):
                    raise ValueError(f"Graph 2 {frame_name} timestamps do not align with the original reference.")
        if len(removed_index):
            hidden_reference = pd.to_numeric(
                df_ground_truth.iloc[removed_index]["dB_dt"], errors="coerce"
            ).to_numpy(dtype=float)
            if not np.isfinite(hidden_reference).all():
                raise ValueError("Graph 2 artificial mask includes a naturally missing reference value.")
            if not df_missing.iloc[removed_index]["dB_dt"].isna().all():
                raise ValueError("Graph 2 available series is not masked at every selected artificial position.")
        reference_values = pd.to_numeric(df_ground_truth["dB_dt"], errors="coerce").to_numpy(dtype=float)
        available_values = pd.to_numeric(df_missing["dB_dt"], errors="coerce").to_numpy(dtype=float)
        expected_available = reference_values.copy()
        expected_available[removed_index] = np.nan
        if not np.array_equal(available_values, expected_available, equal_nan=True):
            raise ValueError("Graph 2 available series differs from the original outside the artificial mask.")

        plot_df_station = df_ground_truth
        plot_df_missing = df_missing
        # Compose the reconstructed display on a copy of the source reference;
        # only artificial positions receive predictions. Natural NaNs remain.
        plot_df_rec = df_ground_truth.copy(deep=True)
        plot_df_rec["dB_dt"] = pd.to_numeric(
            df_ground_truth["dB_dt"], errors="coerce"
        ).to_numpy(dtype=float, copy=True)
        if len(removed_index):
            plot_df_rec.iloc[
                removed_index, plot_df_rec.columns.get_loc("dB_dt")
            ] = pd.to_numeric(
                df_rec.iloc[removed_index]["dB_dt"], errors="coerce"
            ).to_numpy(dtype=float)
        observed_positions = np.setdiff1d(np.arange(len(df_ground_truth)), removed_index)
        if not np.array_equal(
            plot_df_rec["dB_dt"].to_numpy(dtype=float)[observed_positions],
            reference_values[observed_positions],
            equal_nan=True,
        ):
            raise ValueError("Graph 2 reconstruction changed an observed original reference value.")

        if zoom and len(removed_index) > 0:
            width = min(len(df_ground_truth), max(120, min(600, int(len(df_ground_truth) * 0.12))))
            half = width // 2
            counts = np.searchsorted(removed_index, removed_index + half) - np.searchsorted(removed_index, removed_index - half)
            center = int(removed_index[int(np.argmax(counts))])
            start = max(0, center - half)
            end = min(len(df_ground_truth), start + width)
            start = max(0, end - width)
            plot_df_station = df_ground_truth.iloc[start:end]
            plot_df_missing = df_missing.iloc[start:end]
            plot_df_rec = plot_df_rec.iloc[start:end]
            removed_index_plot = [i for i in removed_index if start <= i < end]
        else:
            removed_index_plot = removed_index

        fig = go.Figure()
        original_x = pd.to_datetime(plot_df_station["Date_UTC"], errors="coerce").to_numpy()
        original_y = pd.to_numeric(plot_df_station["dB_dt"], errors="coerce").to_numpy(dtype=float)
        available_x = pd.to_datetime(plot_df_missing["Date_UTC"], errors="coerce").to_numpy()
        reconstructed_x = pd.to_datetime(plot_df_rec["Date_UTC"], errors="coerce").to_numpy()
        if not (len(original_x) == len(original_y) == len(available_x) == len(reconstructed_x)):
            raise ValueError("Graph 2 series have mismatched timestamp and value lengths.")
        if not (np.array_equal(original_x, available_x) and np.array_equal(original_x, reconstructed_x)):
            raise ValueError("Graph 2 series timestamps are not aligned in plotted row order.")

        fig.add_trace(go.Scatter(
            x=original_x, y=original_y, mode="lines", name="Original Reference",
            connectgaps=False, line=dict(color="#7B61A8", width=1.8),
        ))
        natural_missing = np.isnan(original_y)
        if natural_missing.any():
            natural_timestamps = original_x[natural_missing]
            fig.add_trace(go.Scatter(
                x=natural_timestamps, y=np.full(len(natural_timestamps), 0.035),
                yaxis="y2", mode="markers",
                name=f"Natural dB/dt gaps ({len(natural_timestamps):,})",
                marker=dict(color="#7B61A8", size=5, symbol="line-ns"),
                hovertemplate="Natural dB/dt gap<br>Timestamp: %{x}<extra></extra>",
            ))
            fig.update_layout(yaxis2=dict(
                overlaying="y", side="right", range=[0, 1], visible=False,
                showgrid=False, zeroline=False,
            ))
        fig.add_trace(go.Scatter(
            x=available_x, y=pd.to_numeric(plot_df_missing["dB_dt"], errors="coerce").to_numpy(dtype=float),
            mode="lines", name="Available Data", connectgaps=False,
            line=dict(color="#3E9B73", width=1.5),
        ))
        fig.add_trace(go.Scatter(
            x=reconstructed_x, y=pd.to_numeric(plot_df_rec["dB_dt"], errors="coerce").to_numpy(dtype=float),
            mode="lines", name="Reconstructed Series", connectgaps=False,
            line=dict(color="#D96C9D", width=2, dash="solid"),
        ))

        if len(removed_index_plot) > 0:
            missing_only = df_ground_truth.iloc[removed_index_plot]
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(missing_only["Date_UTC"], errors="coerce").to_numpy(),
                y=pd.to_numeric(missing_only["dB_dt"], errors="coerce").to_numpy(dtype=float),
                mode="markers", name="Artificially Removed Points",
                marker=dict(color="#E68A2E", size=7, symbol="circle", line=dict(color="#FFFFFF", width=1)),
            ))

        fig.update_xaxes(title_text="Time")
        if view_window is not None and "Date_UTC" in plot_df_station.columns:
            window_start, window_end = view_window
            fig.update_xaxes(
                range=[pd.Timestamp(window_start), pd.Timestamp(window_end)],
                rangeslider_visible=False,
            )
            fig.update_layout(dragmode="pan")
        fig.update_yaxes(title_text="dB/dt")
        if view_window is not None:
            title = f"Graph 2 - Zoomed Spike Region - {method_name}"
        else:
            title = f"{station} | {missing_type} | {method_name}"
        graph_context = f"graph2:{station}:{missing_type}"
        if view_window is not None:
            graph_context += f":{pd.Timestamp(view_window[0]).isoformat()}:{pd.Timestamp(view_window[1]).isoformat()}"
        reference_values_for_scale = original_y
        if view_window is not None:
            visible_window = pd.to_datetime(plot_df_station["Date_UTC"], errors="coerce").between(
                pd.Timestamp(view_window[0]), pd.Timestamp(view_window[1]), inclusive="both"
            ).to_numpy()
            reference_values_for_scale = original_y[visible_window]
        base_plotly_layout(fig, title, height=470 if zoom else 540, uirevision=graph_context)
        fig.update_yaxes(
            autorange=True, fixedrange=False,
            uirevision=f"{graph_context}:reference-y",
        )
        return fig

    def error_plot(df_station, graph_info, method_name, missing_type, view_window=None):
        df_ground_truth = graph_info.get("df_ground_truth", df_station)
        removed_index = np.asarray(graph_info["removed_index"], dtype=int)
        df_rec = graph_info["df_rec"]
        reference = df_ground_truth.iloc[removed_index]["dB_dt"]
        estimate = df_rec.iloc[removed_index]["dB_dt"]
        residual = reference - estimate
        x = df_ground_truth.iloc[removed_index]["Date_UTC"] if "Date_UTC" in df_ground_truth.columns else removed_index
        fig = go.Figure()
        valid = np.isfinite(reference.to_numpy(dtype=float)) & np.isfinite(estimate.to_numpy(dtype=float))
        reference_values = reference.to_numpy(dtype=float)[valid]
        estimate_values = estimate.to_numpy(dtype=float)[valid]
        residual_values = residual.to_numpy(dtype=float)[valid]
        valid_x = x.iloc[np.flatnonzero(valid)] if hasattr(x, "iloc") else np.asarray(x)[valid]
        fig.add_trace(go.Scatter(
            x=valid_x, y=residual_values, mode="markers", name="Actual − reconstructed",
            marker=dict(color="#D12F70", size=10, symbol="circle", line=dict(color="#7C183F", width=1.5)),
            customdata=np.column_stack([reference_values, estimate_values]),
            hovertemplate=(
                "Timestamp: %{x}<br>Original: %{customdata[0]:.6g}"
                "<br>Reconstructed: %{customdata[1]:.6g}"
                "<br>Residual: %{y:.6g}<extra></extra>"
            ),
        ))
        # Replace the original scatter-only presentation with colored lollipop stems.
        fig.data[-1].visible = False
        positive = residual_values >= 0
        negative = residual_values < 0
        custom_values = np.column_stack([reference_values, estimate_values])
        hover = (
            "Timestamp: %{x}<br>Original value: %{customdata[0]:.6g}"
            "<br>Reconstructed value: %{customdata[1]:.6g}"
            "<br>Residual: %{y:.6g}<extra></extra>"
        )
        for select, name, color, symbol in (
            (positive, "Positive residual (≥ 0)", "#147D64", "circle"),
            (negative, "Negative residual (< 0)", "#C43D58", "diamond"),
        ):
            selected_x = np.asarray(valid_x)[select]
            selected_y = residual_values[select]
            stem_x, stem_y = [], []
            for timestamp, value in zip(selected_x, selected_y):
                stem_x.extend([timestamp, timestamp, None])
                stem_y.extend([0.0, float(value), None])
            if stem_x:
                fig.add_trace(go.Scatter(
                    x=stem_x, y=stem_y, mode="lines", showlegend=False,
                    line=dict(color=color, width=1.5), hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter(
                    x=selected_x, y=selected_y, mode="markers", name=name,
                    marker=dict(color=color, size=11, symbol=symbol, line=dict(color="#FFFFFF", width=1.2)),
                    customdata=custom_values[select], hovertemplate=hover,
                ))
        fig.add_hline(y=0, line=dict(color="#4C9A78", dash="solid", width=1.5))
        if len(residual_values):
            residual_min = float(np.min(residual_values))
            residual_max = float(np.max(residual_values))
            residual_span = residual_max - residual_min
            residual_scale = max(abs(residual_min), abs(residual_max))
            padding = max(residual_span * 0.15, residual_scale * 0.08, np.finfo(float).eps * 100)
            fig.update_yaxes(range=[min(0.0, residual_min - padding), max(0.0, residual_max + padding)])
        fig.update_xaxes(title_text="Timestamp")
        if view_window is not None and "Date_UTC" in df_ground_truth.columns:
            fig.update_xaxes(range=[pd.Timestamp(view_window[0]), pd.Timestamp(view_window[1])])
        fig.update_yaxes(title_text="Residual Error (dB/dt)")
        fig.add_annotation(
            text="Residual = Original Value − Reconstructed Value",
            xref="paper", yref="paper", x=0.5, y=1.14, showarrow=False,
            font=dict(color="#68758D", size=12),
        )
        fig.update_layout(height=490)
        rep_label = f" | seed {graph_info.get('seed', RANDOM_SEED)}"
        return base_plotly_layout(fig, f"{station} | Residual Error | {missing_type} | {method_name}{rep_label}", height=490)

    st.markdown('\n<style>\n.stApp{font-family:Inter,"Segoe UI",Arial,sans-serif!important}\n.stApp h1,.stApp h2,.stApp h3{font-family:Inter,"Segoe UI",Arial,sans-serif!important;letter-spacing:-.035em}\n.block-container{max-width:1480px!important;padding:2rem 3rem 4rem!important}\n.research-hero{position:relative;overflow:hidden;background:radial-gradient(ellipse at 95% 10%,#146D78 0%,transparent 55%),linear-gradient(120deg,#0B192F,#172D4D)!important;padding:2.5rem 2.8rem!important;border-radius:24px!important;box-shadow:0 12px 35px #10243e22}\n.research-hero h1{font-size:clamp(1.8rem,3vw,3rem)!important;line-height:1.12!important;letter-spacing:-.045em!important}\n.hero-kicker,.hero-tags{font-size:.75rem;font-weight:700;letter-spacing:.13em;color:#5EEAD4;margin:0 0 1rem}\n.hero-tags{margin:1.3rem 0 0}.research-hero p{font-size:1rem;max-width:800px;margin-top:1rem!important}\n.workflow{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.8rem;background:white;border:1px solid #DFE6F1;border-radius:14px;padding:1rem 1.4rem;color:#155E75;font-weight:650;font-size:.85rem}.workflow span{color:#94A3B8}\n.research-section{background:transparent!important;border-left:4px solid #0D9488!important;border-radius:0!important;font-size:1.35rem!important;color:#0B192F!important;padding:.3rem .8rem!important;margin:1.7rem 0 .8rem!important}\n[data-testid="stMetric"]{background:white;border:1px solid #DFE6F1;border-top:3px solid #0D9488;border-radius:14px;padding:1rem 1.15rem;box-shadow:0 4px 14px #10243e08;min-height:105px}\n[data-testid="stMetricValue"]{font-size:clamp(1.05rem,1.7vw,1.65rem)!important;color:#0B192F!important;font-weight:750!important}\n[data-testid="stMetricLabel"]{color:#475569!important;font-weight:600}\n[data-testid="stAppViewContainer"] .stButton>button{background:#0D766E!important;border-color:#0D766E!important;color:white!important;min-height:44px}\n[data-testid="stAppViewContainer"] .stButton>button:hover{background:#115E59!important}\n[data-testid="stPlotlyChart"]{border:1px solid #DFE6F1;border-radius:15px;overflow:hidden}\n[data-baseweb="tab-list"]{gap:12px;background:white;border-radius:12px;padding:.35rem .7rem}\n[data-baseweb="tab"]{font-weight:650!important;min-height:48px}\n@media(max-width:800px){.block-container{padding:1rem!important}.research-hero{padding:1.5rem!important}}\n</style>\n', unsafe_allow_html=True)
    st.markdown('\n<style>\n@import url(\'https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap\');\n.stApp, .stApp p, .stApp label, .stApp button {font-family:\'Outfit\',\'Segoe UI\',sans-serif!important;}\n.stApp h1,.stApp h2,.stApp h3,.research-section,[data-testid="stMetricValue"]{font-family:\'Space Grotesk\',\'Segoe UI\',sans-serif!important;}\n.stApp{background:linear-gradient(135deg,#f1f5ff,#faf5ff 48%,#ecfeff)!important;}\n.research-hero{isolation:isolate;min-height:270px;background:linear-gradient(115deg,#10163c,#392078,#075b79,#087f83)!important;background-size:250% 250%!important;animation:aurora 15s ease infinite;}\n.research-hero h1,.research-hero p,.hero-kicker,.hero-tags{position:relative;z-index:2;max-width:72%;}\n.research-hero h1{font-weight:700!important;letter-spacing:-.055em!important;}\n.orbit-art{position:absolute;right:2%;top:50%;width:27%;transform:translateY(-50%);z-index:0;pointer-events:none;}\n.orbit-ring{transform-origin:150px 120px;animation:orbit 18s linear infinite;}\n.signal-line{stroke-dasharray:600;stroke-dashoffset:600;animation:signal 5s ease-in-out infinite;}\n@keyframes aurora{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}\n@keyframes orbit{to{transform:rotate(360deg)}}\n@keyframes signal{0%{stroke-dashoffset:600;opacity:.3}60%,100%{stroke-dashoffset:0;opacity:1}}\n@keyframes enter{from{opacity:0;transform:translateY(9px)}to{opacity:1;transform:translateY(0)}}\n.workflow{background:linear-gradient(100deg,#ede9fe,#dbeafe,#ccfbf1)!important;color:#3730a3!important;border:0!important;}\n.research-section{background:linear-gradient(90deg,#e0e7ff,#f3e8ff 60%,transparent)!important;border-left:5px solid #7c3aed!important;border-radius:9px!important;color:#312e81!important;padding:.7rem 1rem!important;}\n[data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#eef2ff)!important;border-top:4px solid #6366f1!important;transition:transform .2s,box-shadow .2s;animation:enter .45s ease both;}\n[data-testid="stMetric"]:hover{transform:translateY(-4px);box-shadow:0 12px 25px #4338ca22!important;}\n[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#ccfbf1)!important;border-top-color:#0d9488!important;}\n[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#fae8ff)!important;border-top-color:#a855f7!important;}\n[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#ffedd5)!important;border-top-color:#ea580c!important;}\n[data-testid="stAppViewContainer"] .stButton>button{background:linear-gradient(110deg,#4338ca,#7c3aed,#087f83)!important;border:0!important;box-shadow:0 5px 15px #4338ca30;transition:transform .2s;}\n[data-testid="stAppViewContainer"] .stButton>button:hover{transform:translateY(-2px);filter:brightness(1.12);}\n[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{box-shadow:0 7px 24px #312e8110;border-radius:15px;}\n@media(max-width:800px){.orbit-art{opacity:.25;width:48%}.research-hero h1,.research-hero p,.hero-kicker,.hero-tags{max-width:100%}}\n@media(prefers-reduced-motion:reduce){.research-hero,.orbit-ring,.signal-line,[data-testid="stMetric"]{animation:none!important;transition:none!important}.signal-line{stroke-dashoffset:0}}\n</style>', unsafe_allow_html=True)
    project_directory = Path(__file__).resolve().parent
    source_paths = sorted(project_directory.glob("SuperMAG_60s_custom_20240508*rev-0006*.csv"))
    inventory = tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in source_paths)
    sources, rejected = discover_original_supermag_sources(str(project_directory), inventory)
    st.markdown('''<div class="research-hero"><svg class="orbit-art" viewBox="0 0 300 240" aria-hidden="true"><defs><radialGradient id="planet"><stop stop-color="#67e8f9"/><stop offset="1" stop-color="#312e81"/></radialGradient></defs><circle cx="150" cy="120" r="53" fill="url(#planet)" stroke="#a5f3fc"/><g fill="none" stroke="#a5f3fc" opacity=".5"><ellipse cx="150" cy="120" rx="24" ry="53"/><ellipse cx="150" cy="120" rx="43" ry="53"/><path d="M100 105 Q150 125 200 105 M100 135 Q150 155 200 135"/></g><g class="orbit-ring" fill="none" stroke="#c4b5fd"><ellipse cx="150" cy="120" rx="115" ry="40" transform="rotate(-30 150 120)"/><ellipse cx="150" cy="120" rx="115" ry="40" transform="rotate(30 150 120)"/><circle cx="250" cy="65" r="5" fill="#f9a8d4"/></g><path class="signal-line" d="M5 190 L40 190 55 180 65 200 80 160 95 210 110 190 145 190 160 175 170 195 190 190 295 190" fill="none" stroke="#5eead4" stroke-width="2.5"/></svg><div class="hero-kicker">GEOMAGRECONSTRUCT &nbsp; / &nbsp; UiTM FINAL YEAR PROJECT</div><h1>Automated Dashboard for<br>Time-Series Data Reconstruction</h1><p>Geomagnetic disturbance preservation and reconstruction performance evaluation | ABK station</p><div class="hero-tags">4 METHODS &nbsp; • &nbsp; 3 MISSING MECHANISMS &nbsp; • &nbsp; EVENT PRESERVATION</div></div><div class="workflow">01 &nbsp; Select dataset <span>→</span> 02 &nbsp; Configure analysis <span>→</span> 03 &nbsp; Compare methods <span>→</span> 04 &nbsp; Explore & export</div>''', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload SuperMAG reference CSV (optional)", type=["csv"], key="reference_upload")
    if uploaded is not None:
        try:
            raw_upload = pd.read_csv(io.BytesIO(uploaded.getvalue()))
            required = {"Date_UTC", "IAGA", "dbn_nez", "dbe_nez"}
            if not required.issubset(raw_upload.columns):
                raise ValueError("Required columns: " + ", ".join(sorted(required)))
            for col in ["dbn_nez", "dbe_nez"]:
                if not np.isfinite(pd.to_numeric(raw_upload[col].replace(MISSING_VALUE_MARKERS, np.nan), errors="coerce")).all():
                    raise ValueError("Reference magnetic components must be complete.")
            if "ABK" not in raw_upload.IAGA.astype(str).str.strip().unique():
                raise ValueError("ABK station is required.")
            sources = [{"filename": uploaded.name, "stations": sorted(raw_upload.IAGA.astype(str).str.strip().unique()), "sha256": hashlib.sha256(uploaded.getvalue()).hexdigest(), "upload": True}]
        except Exception as exc:
            st.error(str(exc)); st.stop()
    if not sources:
        st.error("Place a complete 8 May or 8–14 May SuperMAG reference CSV in the same folder as this Python file.")
        if rejected:
            st.dataframe(pd.DataFrame(rejected))
        st.stop()
    source_info = st.selectbox("Research dataset", [x for x in sources if "ABK" in x["stations"] and ("_to_" in x["filename"] or x.get("upload"))], format_func=lambda x: ("Seven-day dataset" if "_to_" in x["filename"] else "Single-day dataset") + " | " + ", ".join(x["stations"]) + " | " + x["filename"], help="Choose an original reference CSV. Results are recalculated for each dataset.")
    if not source_info:
        st.error("A seven-day reference CSV containing ABK is required."); st.stop()
    raw = raw_upload.copy() if source_info.get("upload") else pd.read_csv(source_info["path"])
    raw["IAGA"] = raw["IAGA"].astype(str).str.strip()
    raw["Date_UTC"] = pd.to_datetime(raw["Date_UTC"], errors="coerce")
    if raw["Date_UTC"].isna().any():
        st.error("Invalid source timestamps."); st.stop()
    raw = raw.loc[(raw["Date_UTC"] >= pd.Timestamp("2024-05-08")) & (raw["Date_UTC"] < pd.Timestamp("2024-05-15"))].copy()
    if raw.duplicated(["IAGA", "Date_UTC"]).any():
        st.error("Duplicate station timestamps in reference dataset."); st.stop()
    df = prepare_data(raw)
    support_wide = df.pivot(index="Date_UTC", columns="IAGA", values="dB_dt")
    if len(support_wide.columns) < 2:
        st.warning("No supporting station available; ML methods use temporal features only. This differs from the validated cross-station configuration.")
    if df.empty:
        st.error("No data in the required May interval."); st.stop()
    station = "ABK"
    support_rate = 0.0
    patterns = ["MCAR", "MAR", "MNAR"]
    source = df.loc[df.IAGA == station].sort_values("Date_UTC").reset_index(drop=True)
    basis = exclude_first_station_derivative_rows(source)
    if basis.empty or not np.isfinite(basis.dB_dt).all():
        st.error("Complete ABK reference data required."); st.stop()
    threshold = float(basis.dB_dt.abs().quantile(.95))
    st.header("ABK | Geomagnetic Event Reconstruction and Preservation")
    st.caption(f"Station reference P95: {threshold:.6g} nT/s. Exploratory activity threshold, not a validated storm or GIC threshold.")
    a,b = st.columns(2)
    day=a.date_input("Start date (UTC)", pd.Timestamp("2024-05-10").date(), help="First UTC date of the analysis window.", key="abk_start_date")
    clock=a.time_input("Start time (UTC)", pd.Timestamp("2024-05-10 16:00").time(), help="First included UTC minute.", key="abk_start_time", step=60)
    last=b.date_input("End date (UTC, exclusive)", pd.Timestamp("2024-05-13").date(), help="End date of the analysis window.", key="abk_end_date")
    last_clock=b.time_input("End time (UTC, exclusive)", pd.Timestamp("2024-05-13 16:00").time(), help="End time is exclusive; the last included minute is one minute earlier.", key="abk_end_time", step=60)
    start=pd.Timestamp.combine(day,clock); end=pd.Timestamp.combine(last,last_clock)
    window=basis.loc[(basis.Date_UTC>=start)&(basis.Date_UTC<end)].reset_index(drop=True)
    expected=int((end-start).total_seconds()/60)
    rates = [.20, .40]
    if expected<3 or len(window)!=expected or not pd.DatetimeIndex(window.Date_UTC).equals(pd.date_range(start,periods=expected,freq="min")):
        st.warning("Select a complete interval within the reference dataset."); return
    k = st.columns(4)
    k[0].metric("Target station", station)
    k[1].metric("Selected observations", f"{expected:,}", help="Number of one-minute reference samples in the selected interval.")
    k[2].metric("Event duration", f"{expected/60:g} h", help="Duration of the selected analysis window, not continuous high activity.")
    k[3].metric("Reference P95", f"{threshold:.4g} nT/s", help="95th percentile of absolute ABK dB/dt over the full reference period. Fixed across simulations.")
    st.caption("P95 is calculated from absolute dB/dt over the complete 8–14 May ABK reference period, not recalculated for each missing rate. Supporting stations: " + ", ".join(c for c in support_wide.columns if c != station))
    y_range = reference_y_range(np.r_[window.dB_dt.to_numpy(), -threshold, threshold])
    def signal_plot(entry=None, stage="original"):
        fig = go.Figure()
        # Reference is the bottom layer; observed samples and gap predictions
        # are drawn above it, without hiding the reference at missing points.
        fig.add_trace(go.Scatter(x=window.Date_UTC, y=window.dB_dt,
            name="Original Data (Ground Truth)", mode="lines",
            line=dict(color="#7B61A8", width=1.8, dash="solid"), connectgaps=False))
        if entry is not None and stage in ("missing", "reconstructed"):
            fig.add_trace(go.Scatter(x=window.Date_UTC, y=entry["df_missing"].dB_dt,
                name="Simulated Missing Data", mode="lines",
                line=dict(color="#3E9B73", width=1.5, dash="solid"), connectgaps=False))
        if entry is not None and stage == "reconstructed":
            # Match the original dashboard: predictions at artificial gaps
            # plus observed endpoints, rather than covering the entire signal.
            hidden = np.zeros(len(window), dtype=bool)
            hidden[np.asarray(entry["removed_index"], dtype=int)] = True
            keep = hidden.copy()
            keep[1:] |= hidden[:-1]
            keep[:-1] |= hidden[1:]
            y = entry["df_rec"].dB_dt.to_numpy(dtype=float, copy=True)
            y[~keep] = np.nan
            fig.add_trace(go.Scatter(x=window.Date_UTC, y=y,
                name="Reconstructed Data", mode="lines",
                line=dict(color="#D12F70", width=2.5, dash="solid"), connectgaps=False))
        for level, label in [(threshold, "+P95 activity threshold"), (-threshold, "−P95 activity threshold")]:
            fig.add_trace(go.Scatter(x=[window.Date_UTC.iloc[0], window.Date_UTC.iloc[-1]], y=[level, level], mode="lines", name=label, legendgroup="p95", line=dict(color="#E68A2E", width=1.5, dash="solid"), hovertemplate=label+": %{y:.6g} nT/s<extra></extra>"))
        fig.update_yaxes(title_text="dB/dt (nT/s)", range=y_range)
        fig.update_xaxes(title_text="Time (UTC)")
        titles = {"original":"Original Geomagnetic Signal", "missing":"Simulated Missing Data", "reconstructed":"Geomagnetic Signal Reconstruction"}
        return base_plotly_layout(fig, f"ABK | {titles[stage]}", 520, uirevision=f"{start}:{end}:{stage}")
    st.markdown('<div class="research-section">01 / Original geomagnetic signal</div>',unsafe_allow_html=True)
    st.plotly_chart(signal_plot(),use_container_width=True)
    st.markdown('<span style="color:#B45309;font-weight:700">━━ Orange lines: ±P95 threshold for high-activity detection.</span>', unsafe_allow_html=True)
    st.markdown(' <span title="Points at or beyond these thresholds are classified as high activity. This is a statistical indicator, not an official storm or GIC threshold.">ⓘ Threshold information</span>', unsafe_allow_html=True)
    config=(source_info["sha256"],str(start),str(end))
    if st.button("Run full reconstruction analysis · 20% & 40%",type="primary"):
        outputs={}; rows=[]; failures=[]
        progress=st.progress(0, text="Preparing simulations...")
        count=0
        for rate in rates:
            for pattern in patterns:
                masked, ids, meta=create_artificial_missing(window,pattern,rate)
                idx=np.asarray(ids,int); truth=window.loc[idx,"dB_dt"].to_numpy(float)
                for name,fn in METHODS.items():
                    count+=1
                    progress.progress(count/24, text=f"{rate:.0%} · {pattern} · {name}")
                    try:
                        if len(idx)!=round(len(window)*rate): raise ValueError("Requested missing count not achieved")
                        rec=fn(masked.drop(columns=["B_horizontal"],errors="ignore").copy(deep=True))
                        pred=rec.loc[idx,"dB_dt"].to_numpy(float)
                        valid=np.isfinite(truth)&np.isfinite(pred)
                        mae,mse,rmse=calculate_metrics(truth,pred) if valid.all() else (np.nan,)*3
                        peak_ref=float(window.dB_dt.abs().max())
                        peak_rec=float(rec.dB_dt.abs().max()) if np.isfinite(rec.dB_dt).all() else np.nan
                        rows.append({"Missing (%)":int(rate*100),"Missing Type":pattern,"Method":name,"MAE":mae,"MSE":mse,"RMSE":rmse,"Removed Points":len(idx),"Scored Points":int(valid.sum()),"Actual Missing (%)":100*len(idx)/len(window),"Reference Peak":peak_ref,"Reconstructed Peak":peak_rec,"Peak Magnitude Error":abs(peak_ref-peak_rec),**high_activity_metrics(window,truth,pred,threshold),**classification_metrics(truth,pred,threshold),**temporal_metrics(window,rec,idx)})
                        outputs[int(rate*100),pattern,name]=dict(df_ground_truth=window.copy(),df_missing=masked.copy(),df_rec=rec,removed_index=idx,common=valid,meta=meta,seed=RANDOM_SEED)
                    except Exception as exc:
                        failures.append(f"{rate:.0%} / {pattern} / {name}: {exc}")
        progress.empty()
        st.session_state["abk_final_results"]=(config,pd.DataFrame(rows),outputs,failures)
    cached=st.session_state.get("abk_final_results")
    if not cached or cached[0]!=config:
        st.info("Run analysis to compare all 24 configurations. Changing the selected dates requires a new run."); return
    _,table,outputs,failures=cached
    for failure in failures: st.warning(failure)
    if table.empty: st.warning("No valid results."); return
    def section(label):
        st.markdown(f'<div class="research-section">{label}</div>',unsafe_allow_html=True)
    section("02 / Reconstruction performance evaluation")
    c1,c2,c3=st.columns(3)
    rate=c1.radio("Missing percentage",[20,40],horizontal=True,help="Percentage of reference points artificially removed within the selected event.", key="view_rate")
    pattern=c2.selectbox("Missing mechanism",patterns,help="MCAR: random removal. MAR: removal based on observed covariates. MNAR: preferential removal of high absolute signal values.", key="view_pattern")
    subset=table[(table["Missing (%)"]==rate)&(table["Missing Type"]==pattern)]
    methods=[name for name in METHODS if (rate,pattern,name) in outputs]
    if not methods: st.warning("No results for this configuration."); return
    name=c3.selectbox("Reconstruction method",methods,help="Linear: straight-line interpolation. PCHIP: shape-preserving cubic interpolation. KNN: five similar records, distance weighted. XGBoost: boosted decision trees.", key="view_method")
    maincols=["Method","RMSE","Precision","Recall","F1 Score","Actual Missing (%)","Scored Points"]
    st.dataframe(subset[maincols].round(5),hide_index=True,use_container_width=True)
    entry=outputs[rate,pattern,name]
    row=subset[subset.Method==name].iloc[0]
    cards=st.columns(4)
    for card,label in zip(cards,["RMSE","Precision","Recall","F1 Score"]):
        value=row[label]; card.metric(label, f"{value:.4f}" if pd.notna(value) else "Undefined", help={"RMSE":"Root mean square error at hidden points (nT/s). Lower is better.","Precision":"TP/(TP+FP): fraction of predicted high-activity points that are correct.","Recall":"TP/(TP+FN): fraction of actual high-activity points detected.","F1 Score":"Harmonic mean of precision and recall. Higher is better."}[label])
    st.caption(f"Actual missing: {row['Actual Missing (%)']:.2f}% ({int(row['Removed Points']):,} points). All methods share the same seeded mask within this configuration.")
    with st.expander("Simulation methodology and actual candidate pool"):
        st.json(entry["meta"])
        st.caption("MAR and MNAR candidate pools may change with the requested rate; comparisons therefore reflect both rate and candidate-pool changes. Seed 42; one trial per configuration.")
    section("03 / Simulated missing data")
    st.plotly_chart(signal_plot(entry,"missing"),use_container_width=True)
    st.caption("🟠 Orange lines: ±P95 threshold for high-activity detection.")
    section("04 / Geomagnetic signal reconstruction")
    st.plotly_chart(signal_plot(entry,"reconstructed"),use_container_width=True)
    st.caption("🟠 Orange lines: ±P95 threshold for high-activity detection.")
    with st.expander("Graph information"):
        st.caption("All signals use solid lines; genuine missing gaps remain open. All charts share a reference-based initial Y range; zoom out if a prediction exceeds it.")
    section("05 / Geomagnetic disturbance preservation")
    left,right=st.columns([1,1])
    with left:
        st.markdown("**Confusion matrix · artificially hidden points**")
        matrix=[[row.TN,row.FP],[row.FN,row.TP]]
        fig=go.Figure(go.Heatmap(z=matrix,x=["Predicted low","Predicted high"],y=["Actual low","Actual high"],colorscale="Purples",showscale=False,hovertemplate="%{y}<br>%{x}: %{z}<extra></extra>"))
        for i in range(2):
            for j in range(2): fig.add_annotation(x=["Predicted low","Predicted high"][j],y=["Actual low","Actual high"][i],text=str(int(matrix[i][j])) if pd.notna(matrix[i][j]) else "—",showarrow=False,font=dict(color="#172554",size=18))
        fig.update_layout(height=290,margin=dict(l=20,r=20,t=20,b=20),paper_bgcolor="white"); st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("**Signal shape and peak preservation**")
        st.dataframe(pd.DataFrame({"Metric":["Pearson r","Delta RMSE (nT/s)","Peak RMSE (nT/s)","Original |peak| (nT/s)","Reconstructed |peak| (nT/s)","Peak magnitude error (nT/s)"],"Value":[row[k] for k in ["Pearson r","Delta RMSE","Peak RMSE","Reference Peak","Reconstructed Peak","Peak Magnitude Error"]]}).round(5),hide_index=True,use_container_width=True)
    with st.expander("ⓘ How to interpret shape and detection metrics"):
        st.markdown("**TP:** correctly detected high activity. **TN:** correctly detected low activity. **FP:** false high-activity prediction. **FN:** missed high activity.\n\n**Pearson r:** similarity in signal variation; closer to +1 is better. **Delta RMSE:** error in consecutive signal changes; lower is better. **Peak RMSE:** error at hidden high-activity points; lower is better. **Peak magnitude error:** absolute difference between the two whole-window peak magnitudes.")
    st.caption("Classification uses |dB/dt| ≥ P95 at hidden points only. Pearson r and Delta RMSE assess shape; whole-window peak magnitude can include observed points. Undefined scores are not zero.")
    with st.expander("Residual error analysis"):
        st.caption("Residual = original minus reconstructed value at artificially hidden points. Values near zero indicate smaller errors.")
        st.plotly_chart(error_plot(window,entry,name,pattern),use_container_width=True)
    section("06 / Effect of missing data percentage")
    metric=st.selectbox("Comparison metric",["RMSE","Precision","Recall","F1 Score","Peak RMSE","Delta RMSE","Pearson r"], help="Compare both missing rates for the selected mechanism. Lower error metrics and higher skill scores are preferable.")
    compare=table[table["Missing Type"]==pattern].copy(); compare["Rate"]=compare["Missing (%)"].astype(str)+"%"
    fig=px.bar(compare,x="Method",y=metric,color="Rate",barmode="group",color_discrete_map={"20%":"#7B61A8","40%":"#3E9B73"},category_orders={"Rate":["20%","40%"]},template="plotly_white")
    st.plotly_chart(base_plotly_layout(fig,f"{pattern} | {metric} by missing percentage",430),use_container_width=True)
    section("07 / Research findings and conclusion")
    findings=[]
    for (r,mechanism),group in table.groupby(["Missing (%)","Missing Type"],sort=True):
        group=group[group["Scored Points"]==group["Removed Points"]]
        acc=group.dropna(subset=["RMSE"]); det=group.dropna(subset=["F1 Score"])
        def winners(frame,col,minimum):
            if frame.empty:return "Undefined"
            v=frame[col].min() if minimum else frame[col].max()
            return ", ".join(frame.loc[np.isclose(frame[col],v,rtol=1e-9,atol=1e-12),"Method"])+f" ({v:.5g})"
        findings.append({"Missing (%)":r,"Mechanism":mechanism,"Best accuracy (RMSE)":winners(acc,"RMSE",True),"Best detection (F1)":winners(det,"F1 Score",False)})
    summary=pd.DataFrame(findings); st.dataframe(summary,hide_index=True,use_container_width=True)
    st.info("Lower RMSE and higher F1 address different research objectives. If winners differ, report the trade-off rather than declaring a single overall winner. Results apply to ABK, the selected event and this simulated mask design.")
    section("08 / Export research results")
    with st.expander("Complete evaluation table"):
        st.dataframe(table,hide_index=True,use_container_width=True)
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("performance.csv",table.to_csv(index=False))
        z.writestr("findings.csv",summary.to_csv(index=False))
        z.writestr("configuration.json",json.dumps(dict(station=station,start=str(start),end_exclusive=str(end),missing_rates=rates,seed=RANDOM_SEED,threshold=threshold,threshold_basis="ABK complete 8–14 May reference",source_sha256=source_info["sha256"],supporting_stations=[c for c in support_wide.columns if c!=station],failures=failures),indent=2))
        for (r,mechanism,method),e in outputs.items():
            result=window[["Date_UTC","dB_dt"]].rename(columns={"dB_dt":"Reference"}).copy()
            result["Simulated Missing Data"]=e["df_missing"].dB_dt; result["Reconstructed"]=e["df_rec"].dB_dt
            result["Artificially_Removed"]=result.index.isin(e["removed_index"])
            result["Residual"]=(result.Reference-result.Reconstructed).where(result.Artificially_Removed)
            z.writestr(f"{r}_{mechanism}_{method}.csv",result.to_csv(index=False))
            z.writestr(f"{r}_{mechanism}_{method}_mask.json",json.dumps(e["meta"],default=str,indent=2))
    st.download_button("Download complete research results · ZIP",buffer.getvalue(),"ABK_research_results.zip","application/zip")

render_developer_dashboard()
