"""Fraud monitoring dashboard (Streamlit UI). Prediction logic lives in fraud_core.py."""
from __future__ import annotations

import platform
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core.fraud_core as fc
import core.theme as T

PAGE_SIZE = 20
DEFAULT_BULK_LIMIT = 1_000
MAX_BULK_LIMIT = 100_000
PAGES = ["Overview", "Single prediction", "Bulk prediction", "Analytics", "Model & explainability"]
PRED_LABEL = {1: "Predicted fraud", 0: "Predicted legitimate"}
DEFAULT_INPUTS = {"type": "PAYMENT", "amount": 1000.0, "oldbalanceOrg": 10000.0, "newbalanceOrig": 9000.0,
                  "oldbalanceDest": 0.0, "newbalanceDest": 0.0}

st.set_page_config(page_title="Fraud Monitor", page_icon=":material/shield:", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached resources and session state
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def get_model() -> fc.LoadedModel:
    return fc.load_model()


@st.cache_data(show_spinner=False)
def cached_row_count(path: str, mtime: float) -> int:  # mtime busts the cache when the file changes
    return fc.count_csv_rows(Path(path))


def init_state() -> None:
    for key, val in {"page": PAGES[0], "th_med": 0.25, "th_high": 0.50, "monitor": None, "selected": None,
                     "table_nonce": 0, "inspect_pick": None, "single": None, "bulk": None}.items():
        st.session_state.setdefault(key, val)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-head"><div class="t">{title}</div><div class="subtle">{subtitle}</div></div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Monitoring dataset (paged scoring)
# --------------------------------------------------------------------------- #
def init_monitor(model: fc.LoadedModel) -> None:
    path = fc.find_dataset()
    if path:
        mon = {"kind": "file", "name": path.name, "path": path,
               "total": cached_row_count(str(path), path.stat().st_mtime), "demo": None}
    else:
        demo = fc.make_demo_transactions(model.schema, n=PAGE_SIZE)
        mon = {"kind": "synthetic", "name": "Synthetic demonstration data", "path": None,
               "total": len(demo), "demo": demo}
    mon.update(next_offset=0, frame=pd.DataFrame(), rejected=pd.DataFrame(), error=None)
    st.session_state.monitor = mon
    load_more()


def load_more() -> None:
    """Read, validate and score the next page; earlier predictions are kept untouched."""
    model, mon = get_model(), st.session_state.monitor
    off = mon["next_offset"]
    if off >= mon["total"]:
        return
    try:
        raw = (fc.read_csv_page(mon["path"], off, PAGE_SIZE) if mon["kind"] == "file"
               else mon["demo"].iloc[off:off + PAGE_SIZE])
        mon["next_offset"] = off + len(raw)
        res = fc.validate_transactions(raw, model.schema, row_offset=off + 1)
        if res.missing_columns:
            mon["error"] = f"Dataset is missing model columns: {', '.join(res.missing_columns)}"
            return
        mon["rejected"] = pd.concat([mon["rejected"], res.rejected], ignore_index=True)
        if len(res.valid):
            scored = fc.append_predictions(model, res.valid, fc.Thresholds())
            mon["frame"] = pd.concat([mon["frame"], scored], ignore_index=True)
    except Exception as exc:  # noqa: BLE001 - keep the app usable and explain
        mon["error"] = f"Could not load records {off + 1}-{off + PAGE_SIZE}: {exc}"


# --------------------------------------------------------------------------- #
# Shared rendering helpers
# --------------------------------------------------------------------------- #
def label_of(col: str) -> str:
    return fc.FEATURE_LABELS.get(col, col)


def build_display(frame: pd.DataFrame, th: fc.Thresholds, schema: fc.ModelSchema) -> pd.DataFrame:
    f = fc.apply_thresholds(frame, th)
    out = pd.DataFrame({"Record": f["source_row"].astype(int)})
    out["Prediction"] = f["predicted_class"].map(PRED_LABEL)
    out["Fraud probability"] = f["fraud_probability"]
    out["Risk"] = f["risk_category"]
    if "nameOrig" in f.columns:
        out["Sender account"] = f["nameOrig"]
    for col in schema.features:
        out[label_of(col)] = f[col].round(2) if col in schema.numeric else f[col]
    labels = fc.extract_labels(f)
    if labels is not None:
        out["Dataset label"] = labels.map({1: "Labelled fraud", 0: "Labelled legitimate"})
    return out


def _tint(value: str) -> str:
    color = {**T.CLASS_COLOR, **T.RISK_COLOR}.get(value)
    return f"color: {color}; font-weight: 600" if color else ""


def table_config(schema: fc.ModelSchema, frame: pd.DataFrame) -> dict:
    cfg = {"Record": st.column_config.NumberColumn("Record #", format="%d", width="small"),
           "Prediction": st.column_config.TextColumn("Prediction", width="medium"),
           "Fraud probability": st.column_config.ProgressColumn("Fraud probability", min_value=0.0, max_value=1.0,
                                                                format="%.4f")}
    for col in schema.numeric:
        cfg[label_of(col)] = st.column_config.NumberColumn(label_of(col), format="localized")
    return cfg


def score_caption(model: fc.LoadedModel) -> str:
    clf = model.pipeline.steps[-1][1]
    base = "Predictions are model outputs, not confirmed fraud. "
    if getattr(clf, "class_weight", None):
        base += ("The model was trained with class weights and its scores have not been checked for calibration; "
                 "treat them as ranking scores rather than real-world probabilities.")
    else:
        base += "Calibration of the scores has not been evaluated."
    return base


def transaction_characteristics(row: pd.Series) -> list[tuple[str, str]]:
    """Observations computed directly from the input values (not model explanations)."""
    need = {"amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}
    if not need <= set(row.index):
        return []
    a, so, sn, do, dn = (float(row[c]) for c in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"])
    s_delta, d_delta = so - sn, dn - do
    return [
        ("Amount / sender balance before", f"{a / so:.1%}" if so > 0 else "n/a (sender balance was 0)"),
        ("Sender balance change", "matches amount" if np.isclose(s_delta, a, atol=0.01) else f"{-s_delta:+,.2f} (amount {a:,.2f})"),
        ("Receiver balance change", "matches amount" if np.isclose(d_delta, a, atol=0.01) else f"{d_delta:+,.2f} (amount {a:,.2f})"),
        ("Sender account emptied", "Yes" if so > 0 and sn == 0 else "No"),
        ("Receiver balance recorded as 0 before and after", "Yes" if do == 0 and dn == 0 else "No"),
    ]


def render_result(model: fc.LoadedModel, row: pd.DataFrame, prob: float, th: fc.Thresholds, key: str,
                  dataset_label: str | None = None) -> None:
    pred = int(prob >= th.high)
    risk = str(fc.risk_category([prob], th)[0])
    color = T.RISK_COLOR[risk]
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown(
            f'<div class="result" style="border-left-color:{color}"><div class="subtle">MODEL PREDICTION</div>'
            f'<div class="big">{PRED_LABEL[pred]}</div><div style="margin-top:8px">'
            f'{T.badge(risk + " risk", color)}&nbsp; <span class="subtle">fraud probability</span> '
            f'<b>{prob:.4f}</b></div>'
            + (f'<div class="subtle" style="margin-top:8px">Dataset label: {dataset_label}</div>' if dataset_label else "")
            + "</div>", unsafe_allow_html=True)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob, number={"valueformat": ".3f"},
            gauge={"axis": {"range": [0, 1]}, "bar": {"color": color, "thickness": 0.25},
                   "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                   "steps": [{"range": [0, th.medium], "color": T.C["legit"] + "33"},
                             {"range": [th.medium, th.high], "color": T.C["medium"] + "33"},
                             {"range": [th.high, 1], "color": T.C["fraud"] + "33"}]}))
        st.plotly_chart(T.style_fig(gauge, 200), key=f"{key}_gauge")
        chars = transaction_characteristics(row.iloc[0])
        if chars:
            st.markdown("**Transaction characteristics**")
            st.dataframe(pd.DataFrame(chars, columns=["Observation", "Value"]), hide_index=True, key=f"{key}_chars")
            st.caption("Computed from the input values; these are observations, not model explanations.")
    with right:
        try:
            exp = fc.explain_transaction(model, row)
        except Exception as exc:
            st.warning(f"SHAP explanation unavailable: {exc}")
            return

        if exp is None:
            st.info("Explanation unavailable for this model.")
            return

        table, base_value = exp
        top = table.head(8).iloc[::-1]

        fig = go.Figure(go.Bar(
            x=top["contribution"],
            y=top["feature"],
            orientation="h",
            marker_color=[
                T.C["fraud"] if v > 0 else T.C["legit"]
                for v in top["contribution"]
            ]
        ))

        fig.update_layout(title="SHAP feature contributions (log-odds)")
        st.plotly_chart(T.style_fig(fig, 340), key=f"{key}_contrib")

        st.caption(
            f"Base value: {base_value:+.3f}. "
            f"Positive SHAP values push toward fraud; "
            f"negative values push toward legitimate."
        )
        # exp = fc.explain_transaction(model, row)
        # if exp is None:
        #     st.markdown(T.note(f"Feature contributions are not available for {model.classifier_name}."),
        #                 unsafe_allow_html=True)
        #     return
        # table, intercept = exp
        # top = table.head(8).iloc[::-1]
        # fig = go.Figure(go.Bar(x=top["contribution"], y=top["feature"], orientation="h",
        #                        marker_color=[T.C["fraud"] if v > 0 else T.C["legit"] for v in top["contribution"]]))
        # fig.update_layout(title="Feature contributions to the model's log-odds")
        # st.plotly_chart(T.style_fig(fig, 340), key=f"{key}_contrib")
        # total = intercept + table["contribution"].sum()
        # st.caption(f"Red pushes toward 'fraud', green toward 'legitimate'. Intercept {intercept:+.3f} + "
        #            f"contributions {table['contribution'].sum():+.3f} = log-odds {total:+.3f}. "
        #            "Contribution = coefficient x preprocessed value; exact for this linear model.")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def pick_record_cb() -> None:
    st.session_state.selected = st.session_state.inspect_pick


def close_detail_cb() -> None:
    st.session_state.selected = None
    st.session_state.inspect_pick = None
    st.session_state.table_nonce += 1  # also resets the table's row highlight


def page_overview(model: fc.LoadedModel, th: fc.Thresholds) -> None:
    mon = st.session_state.monitor
    page_header("Transaction monitoring", f"Source: {mon['name']}")
    if mon["kind"] == "synthetic":
        st.markdown(T.note("No transaction CSV was found next to the app, so this view shows 20 SYNTHETIC demonstration "
                           "records generated in the model's input schema. They are not real transactions and carry "
                           "no fraud labels. Place your dataset in data/ to monitor real records.", warn=True),
                    unsafe_allow_html=True)
        st.write("")
    if mon["error"]:
        st.error(mon["error"])
    frame = fc.apply_thresholds(mon["frame"], th) if len(mon["frame"]) else mon["frame"]
    n = len(frame)
    fraud = int((frame["predicted_class"] == 1).sum()) if n else 0
    avg = float(frame["fraud_probability"].mean()) if n else float("nan")
    cards = [("Total transactions available", f"{mon['total']:,}", "DATASET", ""),
             ("Transactions analyzed", f"{n:,}", "MODEL", ""),
             ("Predicted fraud", f"{fraud:,}", "MODEL", "fraud"),
             ("Predicted legitimate", f"{n - fraud:,}", "MODEL", "legit"),
             ("Predicted fraud rate", f"{fraud / n:.1%}" if n else "-", "MODEL", ""),
             ("Avg. fraud probability", f"{avg:.2%}" if n else "-", "MODEL", "")]
    for col, c in zip(st.columns(6), cards):
        col.markdown(T.kpi(*c), unsafe_allow_html=True)
    st.caption(score_caption(model))
    if len(mon["rejected"]):
        with st.expander(f"{len(mon['rejected'])} loaded record(s) could not be scored"):
            st.dataframe(mon["rejected"], hide_index=True, key="mon_rejected")

    st.subheader("Recent transactions")
    if not n:
        st.info("No scorable records are loaded.")
        return
    disp = build_display(mon["frame"], th, model.schema)
    styled = disp.style.map(_tint, subset=["Prediction", "Risk"])
    event = st.dataframe(styled, hide_index=True, on_select="rerun", selection_mode="single-row",
                         column_config=table_config(model.schema, mon["frame"]),
                         key=f"tx_table_{st.session_state.table_nonce}")
    if event.selection.rows:
        st.session_state.selected = int(disp.iloc[event.selection.rows[0]]["Record"])
        st.session_state.inspect_pick = st.session_state.selected
    c1, c2, c3 = st.columns([1, 2, 3], vertical_alignment="center")
    c1.button("Load more", on_click=load_more, disabled=mon["next_offset"] >= mon["total"], type="primary",
              key="load_more")
    records = [None] + [int(r) for r in mon["frame"]["source_row"]]
    c2.selectbox("Inspect record", records, key="inspect_pick", on_change=pick_record_cb,
                 format_func=lambda r: "Select a record..." if r is None else f"Record #{r}",
                 label_visibility="collapsed")
    c3.caption(f"Showing {n:,} of {mon['total']:,} records. Select a row or use the selector to open details. "
               "'Record #' is the row position in the source; the dataset has no transaction ID column.")

    sel = st.session_state.selected
    if sel is not None:
        match = mon["frame"][mon["frame"]["source_row"] == sel]
        if len(match):
            with st.container(border=True):
                h1, h2 = st.columns([5, 1])
                h1.subheader(f"Transaction details: record #{sel}")
                h2.button("Close", key="close_detail", on_click=close_detail_cb)
                labels = fc.extract_labels(match)
                ds_label = None if labels is None else {1: "labelled fraud", 0: "labelled legitimate"}[int(labels.iloc[0])]
                render_result(model, match.iloc[[0]], float(match["fraud_probability"].iloc[0]), th, "detail", ds_label)


def page_single(model: fc.LoadedModel, th: fc.Thresholds) -> None:
    page_header("Single transaction test", "Score one transaction with the saved pipeline.")
    schema = model.schema
    with st.form("single_form"):
        cols = st.columns(2)
        values: dict = {}
        for i, col in enumerate(schema.features):
            with cols[i % 2]:
                if col in schema.categorical:
                    opts = list(schema.categorical[col])
                    default = DEFAULT_INPUTS.get(col)
                    values[col] = st.selectbox(label_of(col), opts, index=opts.index(default) if default in opts else 0,
                                               help="Options come from the categories the model was trained on.")
                else:
                    values[col] = st.number_input(label_of(col), min_value=0.0, max_value=1e12, step=100.0,
                                                  value=float(DEFAULT_INPUTS.get(col, 0.0)), format="%.2f")
        submitted = st.form_submit_button("Run prediction", type="primary")
    if submitted:
        row = pd.DataFrame([values])
        res = fc.validate_transactions(row, schema)
        if len(res.rejected):
            st.error("Input rejected: " + res.rejected["rejection_reason"].iloc[0])
        else:
            row = res.valid[list(schema.features)]  # raw features, passed unchanged to the saved pipeline
            st.session_state.single = {"row": row, "prob": float(fc.predict_proba(model, row)[0])}
    out = st.session_state.single
    if out:
        st.divider()
        render_result(model, out["row"], out["prob"], th, "single")
        st.caption(score_caption(model))
    else:
        st.info("Enter transaction details and select Run prediction.")


def run_bulk(uploaded, limit: int, model: fc.LoadedModel) -> None:
    try:
        raw = pd.read_csv(uploaded, dtype=str, nrows=limit + 1)
    except pd.errors.EmptyDataError:
        st.error("The file is empty.")
        return
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        st.error(f"The file could not be parsed as CSV: {exc}")
        return
    if raw.empty:
        st.error("The file has a header but no rows.")
        return
    if len(raw) > limit:
        st.error(f"The file has more than {limit:,} rows. Split it, or raise the limit under Advanced settings "
                 f"(maximum {MAX_BULK_LIMIT:,}).")
        return
    res = fc.validate_transactions(raw, model.schema)
    if res.missing_columns:
        st.error(f"Missing required column(s): {', '.join(res.missing_columns)}. Column names are case-sensitive. "
                 f"Required: {', '.join(model.schema.features)}.")
        return
    if res.valid.empty:
        st.error("No valid rows to score. See the rejection reasons below.")
        st.dataframe(res.rejected, hide_index=True, key="bulk_all_rejected")
        return
    valid = res.valid.assign(duplicate_input=res.duplicate_mask.values)
    with st.spinner(f"Scoring {len(valid):,} transactions..."):
        scored = fc.append_predictions(model, valid, fc.Thresholds())
    st.session_state.bulk = {"name": uploaded.name, "frame": scored, "rejected": res.rejected,
                             "total": res.total_rows, "duplicates": int(res.duplicate_mask.sum())}


def page_bulk(model: fc.LoadedModel, th: fc.Thresholds) -> None:
    page_header("Bulk CSV prediction", "Upload transactions, score them in one batch and download the report.")
    schema = model.schema
    with st.expander("Required file format", expanded=False):
        spec = [{"Column": c, "Type": "text", "Allowed values": ", ".join(schema.categorical[c])} for c in schema.categorical]
        spec += [{"Column": c, "Type": "number >= 0", "Allowed values": "no blanks"} for c in schema.numeric]
        st.dataframe(pd.DataFrame(spec), hide_index=True, key="bulk_spec")
        st.caption("Extra columns are kept in the report. An 'isFraud' column (0/1), if present, is used only for "
                   "optional evaluation in Analytics.")
        st.download_button("Download header-only template", ",".join(schema.features) + "\n", "transactions_template.csv",
                           "text/csv", key="dl_template")
    with st.expander("Advanced settings"):
        limit = st.number_input("Maximum rows per request", 1, MAX_BULK_LIMIT, DEFAULT_BULK_LIMIT, step=1000,
                                help="Default is 1,000. Larger files are scored in chunks of 10,000 rows.")
    uploaded = st.file_uploader("Transactions CSV", type=["csv"], key="bulk_upload")
    if st.button("Run predictions", type="primary", disabled=uploaded is None):
        st.session_state.bulk = None
        run_bulk(uploaded, int(limit), model)

    bulk = st.session_state.bulk
    if not bulk:
        return
    frame = fc.apply_thresholds(bulk["frame"], th)
    fraud = int((frame["predicted_class"] == 1).sum())
    st.divider()
    st.subheader(f"Results for {bulk['name']}")
    cards = [("Rows in file", f"{bulk['total']:,}", "DATASET", ""), ("Scored", f"{len(frame):,}", "MODEL", ""),
             ("Rejected rows", f"{len(bulk['rejected']):,}", "DATASET", "fraud" if len(bulk["rejected"]) else ""),
             ("Duplicate rows", f"{bulk['duplicates']:,}", "DATASET", ""),
             ("Predicted fraud", f"{fraud:,}", "MODEL", "fraud"), ("Predicted fraud rate", f"{fraud / len(frame):.1%}", "MODEL", "")]
    for col, c in zip(st.columns(6), cards):
        col.markdown(T.kpi(*c), unsafe_allow_html=True)
    st.caption(score_caption(model))
    if bulk["duplicates"]:
        st.warning(f"{bulk['duplicates']:,} row(s) repeat an earlier row's feature values. They were scored and are "
                   "flagged in the 'duplicate_input' column.")
    if len(bulk["rejected"]):
        with st.expander(f"{len(bulk['rejected']):,} row(s) were not scored: reasons", expanded=True):
            st.dataframe(bulk["rejected"], hide_index=True, key="bulk_rejected")
            st.download_button("Download rejected rows (CSV)", bulk["rejected"].to_csv(index=False), "rejected_rows.csv",
                               "text/csv", key="dl_rejected")

    f1, f2 = st.columns([3, 1])
    risks = f1.multiselect("Filter by risk category", list(fc.RISK_LEVELS), default=list(fc.RISK_LEVELS), key="bulk_risk")
    only_fraud = f2.toggle("Predicted fraud only", key="bulk_only_fraud")
    view = frame[frame["risk_category"].isin(risks)]
    if only_fraud:
        view = view[view["predicted_class"] == 1]
    view = view.sort_values("fraud_probability", ascending=False)
    shown = view.copy()
    shown["predicted_class"] = shown["predicted_class"].map(PRED_LABEL)
    shown = shown.rename(columns={"predicted_class": "Prediction"})
    data = shown.style.map(_tint, subset=["Prediction", "risk_category"]) if len(shown) <= 2000 else shown
    st.dataframe(data, hide_index=True, key="bulk_table",
                 column_config={"fraud_probability": st.column_config.ProgressColumn(
                     "fraud_probability", min_value=0.0, max_value=1.0, format="%.4f")})
    st.caption(f"{len(view):,} of {len(frame):,} scored rows shown, sorted by fraud probability. 'source_row' is the "
               "row number in your file (header = row 1).")
    st.download_button("Download prediction report (CSV)", frame.to_csv(index=False), f"predictions_{Path(bulk['name']).stem}.csv",
                       "text/csv", type="primary", key="dl_report")


def page_analytics(model: fc.LoadedModel, th: fc.Thresholds) -> None:
    page_header("Fraud analytics", "Charts describe model predictions on the loaded rows, not confirmed fraud.")
    sources = {}
    mon = st.session_state.monitor
    if mon and len(mon["frame"]):
        sources["Monitoring dataset (loaded rows)"] = mon["frame"]
    if st.session_state.bulk:
        sources["Bulk upload results"] = st.session_state.bulk["frame"]
    if not sources:
        st.info("No scored transactions yet.")
        return
    name = st.radio("Data source", list(sources), horizontal=True, key="an_source")
    f = fc.apply_thresholds(sources[name], th)
    f["Prediction"] = f["predicted_class"].map(PRED_LABEL)
    type_col = next(iter(model.schema.categorical), None)
    amt_col = "amount" if "amount" in model.schema.numeric else model.schema.numeric[0]
    k = f"an_{name[:4]}"
    cmap = T.CLASS_COLOR

    c1, c2 = st.columns(2)
    counts = f["Prediction"].value_counts().reset_index()
    fig = px.pie(counts, names="Prediction", values="count", hole=0.6, color="Prediction", color_discrete_map=cmap,
                 title="Predicted fraud vs legitimate")
    c1.plotly_chart(T.style_fig(fig), key=f"{k}_donut")
    risk = f["risk_category"].value_counts().reindex(fc.RISK_LEVELS, fill_value=0).reset_index()
    fig = px.bar(risk, x="risk_category", y="count", color="risk_category", color_discrete_map=T.RISK_COLOR,
                 title="Transaction risk breakdown", labels={"risk_category": "Risk category", "count": "Transactions"})
    fig.update_layout(showlegend=False)
    c2.plotly_chart(T.style_fig(fig), key=f"{k}_risk")

    if type_col:
        c3, c4 = st.columns(2)
        by_type = f.groupby([type_col, "Prediction"]).size().reset_index(name="count")
        fig = px.bar(by_type, x=type_col, y="count", color="Prediction", color_discrete_map=cmap, barmode="stack",
                     title="Transaction types and predicted fraud counts", labels={type_col: label_of(type_col)})
        c3.plotly_chart(T.style_fig(fig), key=f"{k}_bytype")
        rate = f.groupby(type_col)["predicted_class"].mean().mul(100).reset_index(name="pct")
        fig = px.bar(rate, x=type_col, y="pct", title="Predicted fraud percentage by transaction type",
                     labels={"pct": "% predicted fraud", type_col: label_of(type_col)})
        fig.update_traces(marker_color=T.C["fraud"])
        c4.plotly_chart(T.style_fig(fig), key=f"{k}_rate")

    c5, c6 = st.columns(2)
    pos = f[f[amt_col] > 0]
    fig = px.histogram(pos, x=amt_col, color="Prediction", color_discrete_map=cmap, nbins=40, log_x=True,
                       barmode="overlay", opacity=0.75, title=f"{label_of(amt_col)} distribution (log scale)")
    c5.plotly_chart(T.style_fig(fig), key=f"{k}_amt")
    if len(pos) < len(f):
        c5.caption(f"{len(f) - len(pos)} zero-amount transaction(s) omitted from the log-scale chart.")
    fig = px.histogram(f, x="fraud_probability", nbins=40, title="Fraud probability distribution")
    fig.update_traces(marker_color=T.C["accent"])
    fig.add_vline(x=th.medium, line_dash="dot", line_color=T.C["medium"], annotation_text="Medium")
    fig.add_vline(x=th.high, line_dash="dot", line_color=T.C["fraud"], annotation_text="High")
    c6.plotly_chart(T.style_fig(fig), key=f"{k}_prob")

    fig = px.scatter(pos, x=amt_col, y="fraud_probability", color="risk_category", color_discrete_map=T.RISK_COLOR,
                     category_orders={"risk_category": list(fc.RISK_LEVELS)}, log_x=True, opacity=0.7,
                     title="Risk map: amount vs fraud probability", labels={"risk_category": "Risk"})
    st.plotly_chart(T.style_fig(fig, 380), key=f"{k}_scatter")

    labels = fc.extract_labels(f)
    st.subheader("Evaluation against dataset labels")
    if labels is None:
        st.markdown(T.note("These rows carry no usable 'isFraud' label, so no evaluation metrics can be computed. "
                           "Charts above show predictions only."), unsafe_allow_html=True)
    else:
        cm = pd.crosstab(labels, f["predicted_class"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        m = fc.metrics_from_confusion(cm.values)
        st.markdown(T.note("Computed on the loaded rows only. If these rows were part of the model's training data this "
                           "is NOT held-out performance; use the Model page for the hold-out results.", warn=True),
                    unsafe_allow_html=True)
        cols = st.columns(4)
        for col, (lab, key) in zip(cols, [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("Accuracy", "accuracy")]):
            col.metric(lab, "n/a" if np.isnan(m[key]) else f"{m[key]:.3f}")
        st.plotly_chart(confusion_fig(cm.values.tolist(), "Confusion matrix (loaded rows)"), key=f"{k}_cm")


def confusion_fig(cm: list[list[int]], title: str) -> go.Figure:
    # Log-scaled colour so small cells (e.g. false negatives) stay visible next to very large ones.
    counts = np.array(cm, dtype=float)
    fig = px.imshow(np.log10(counts + 1), x=["Predicted legitimate", "Predicted fraud"],
                    y=["Actually legitimate", "Actually fraud"], title=title, aspect="auto",
                    color_continuous_scale=[[0, "#3B82F6"], [1, "#1E3A8A"]])
    fig.update_traces(text=[[f"{int(v):,}" for v in row] for row in counts], texttemplate="%{text}",
                      textfont=dict(color="white", size=15), hovertemplate="%{y} / %{x}: %{text}<extra></extra>")
    fig.update_layout(coloraxis_showscale=False)
    return T.style_fig(fig, 320)


def apply_threshold_cb(value: float) -> None:
    st.session_state.th_high = float(value)
    st.session_state.th_med = min(st.session_state.th_med, round(value - 0.01, 2))


def page_model(model: fc.LoadedModel, th: fc.Thresholds) -> None:
    page_header("Model performance & explainability", "Evaluation results come from the notebook or model_metrics.json.")
    ev = fc.load_evaluation()
    tab_eval, tab_thr, tab_exp, tab_pipe = st.tabs(["Evaluation", "Threshold analysis", "Explainability", "Pipeline"])

    with tab_eval:
        models = ev["models"]
        st.caption(f"Source: {ev['source']}. Hold-out results only; training-set metrics are never shown.")
        rows = {}
        for name, d in models.items():
            met = dict(d.get("metrics") or {})
            if "confusion_matrix" in d:
                for k, v in fc.metrics_from_confusion(d["confusion_matrix"]).items():
                    met.setdefault(k, v)
            rows[name + (" (deployed)" if d.get("deployed") else "")] = met
        names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC",
                 "pr_auc": "PR-AUC", "specificity": "Specificity", "mcc": "MCC"}
        table = pd.DataFrame(rows).T.reindex(columns=list(names)).rename(columns=names)
        st.dataframe(table.map(lambda v: "not available" if pd.isna(v) else f"{v:.4f}"), key="metric_table")
        deployed = next((n for n, d in models.items() if d.get("deployed")), None)
        if deployed and "confusion_matrix" in models[deployed]:
            cm = models[deployed]["confusion_matrix"]
            a, b = st.columns([1, 1])
            a.plotly_chart(confusion_fig(cm, f"Confusion matrix: {deployed} (hold-out)"), key="eval_cm")
            (tn, fp), (fn, tp) = cm
            b.markdown(f"**Reading the deployed model's result**\n\n- Recall is high: **{tp:,} of {tp + fn:,}** frauds were caught.\n"
                       f"- Precision is low: **{fp / (tp + fp):.1%}** of flagged transactions were legitimate "
                       f"({fp:,} false alarms vs {tp:,} true detections).\n"
                       "- This is at the default 0.5 decision threshold; see the Threshold analysis tab.")
        if len(models) == 1:
            st.markdown(T.note("Model comparison unavailable: the notebook trains and saves only Logistic Regression. Random "
                               "Forest, LightGBM, CatBoost and XGBoost are imported but not trained, so there are no results "
                               "to compare and no selection rationale can be derived. ROC-AUC and PR-AUC were never computed. "
                               "Run the provided notebook cells to add them.", warn=True), unsafe_allow_html=True)
        if ev.get("optuna"):
            st.subheader("Optuna optimisation")
            st.json(ev["optuna"])
        else:
            st.caption("No Optuna study is present in the notebook (the library is installed but never used).")
        st.subheader("Deployed classifier parameters (from the saved pipeline)")
        st.json({k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                 for k, v in model.pipeline.steps[-1][1].get_params().items()}, expanded=False)

    with tab_thr:
        sweep = ev.get("threshold_table")
        st.markdown("Thresholds are business parameters, not universal fraud definitions. Choose them on **validation** "
                    "data using the precision/recall trade-off and the relative cost of a missed fraud (false negative) "
                    "versus a wrongly blocked customer (false positive). Calibrate the scores before reading them as probabilities.")
        if not sweep:
            st.markdown(T.note("No threshold sweep available. Run notebook Cell A (see notebook_cells/) to export one into model_metrics.json."),
                        unsafe_allow_html=True)
        else:
            sw = pd.DataFrame(sweep)
            fig = go.Figure()
            for col, color in [("precision", T.C["accent"]), ("recall", T.C["legit"]), ("f1", T.C["medium"])]:
                fig.add_scatter(x=sw["threshold"], y=sw[col], name=col, line=dict(color=color))
            fig.add_vline(x=th.high, line_dash="dot", line_color=T.C["fraud"], annotation_text="current")
            fig.update_layout(title="Hold-out precision / recall / F1 vs decision threshold", xaxis_title="Threshold")
            st.plotly_chart(T.style_fig(fig, 360), key="thr_curve")
            rec = ev.get("recommended")
            if rec:
                st.markdown(f"**Cost-based suggestion:** threshold **{rec['threshold']:.2f}** "
                            f"(precision {rec['precision']:.3f}, recall {rec['recall']:.3f}) under the assumption "
                            f"{rec.get('assumption', 'stated in the notebook cell')}. Change the assumption to match your business.")
                st.button("Use this threshold", on_click=apply_threshold_cb, args=(rec["threshold"],), key="apply_thr")
            st.dataframe(sw, hide_index=True, key="thr_table")

    with tab_exp:
        mon = st.session_state.monitor
        frame = mon["frame"]

        if mon["kind"] == "synthetic":
            st.info("Global SHAP importance is illustrative because the loaded records are synthetic.")

        if frame.empty:
            st.info("Load transaction records to calculate SHAP importance.")
        else:
            try:
                coefs = fc.global_coefficients(
                    model,
                    frame[list(model.schema.features)]
                )

                if coefs is not None:
                    top = coefs.head(10).iloc[::-1]

                    fig = go.Figure(go.Bar(
                        x=top["importance"],
                        y=top["feature"],
                        orientation="h"
                    ))

                    fig.update_layout(
                        title="Global feature importance (mean absolute SHAP value)"
                    )

                    st.plotly_chart(
                        T.style_fig(fig, 380),
                        key="global_shap"
                    )

            except Exception as exc:
                st.warning(f"SHAP explanation unavailable: {exc}")



    # with tab_exp:
    #     coefs = fc.global_coefficients(model)
    #     if coefs is None:
    #         st.markdown(T.note(f"Explanations are not implemented for {model.classifier_name}. SHAP's TreeExplainer could be "
    #                            "added for tree models; it is intentionally not installed to keep dependencies small."),
    #                     unsafe_allow_html=True)
    #     else:
    #         st.markdown("Logistic Regression is linear, so its explanation is exact and needs no SHAP approximation: each "
    #                     "feature's contribution to the log-odds is its coefficient times its preprocessed value. Numeric "
    #                     "features are standardised, so coefficient sizes are comparable; one-hot columns are relative to the "
    #                     "dropped reference category.")
    #         top = coefs.iloc[::-1]
    #         fig = go.Figure(go.Bar(x=top["coefficient"], y=top["feature"], orientation="h",
    #                                marker_color=[T.C["fraud"] if v > 0 else T.C["legit"] for v in top["coefficient"]]))
    #         fig.update_layout(title="Global feature importance: model coefficients (log-odds per unit)")
    #         st.plotly_chart(T.style_fig(fig, 380), key="global_coef")
    #         st.caption("Positive coefficients raise the fraud score. Coefficients with large magnitude on correlated inputs "
    #                    "(e.g. old/new balances) should be read together, not individually. Per-transaction contributions "
    #                    "are shown on the Overview and Single prediction pages.")

    with tab_pipe:
        s = model.schema
        st.dataframe(pd.DataFrame([{"Input column": c, "Kind": "categorical" if c in s.categorical else "numeric",
                                    "Training categories": ", ".join(s.categorical.get(c, ()))} for c in s.features]),
                     hide_index=True, key="schema_table")
        st.write({"Classifier": model.classifier_name, "Classes": [int(c) for c in model.classes],
                  "Positive class index": model.positive_index, "scikit-learn (runtime)": model.sklearn_version,
                  "Python (runtime)": platform.python_version(), "Model file SHA-256": model.sha256})
        st.caption("Only load pickle files that you created yourself: unpickling can execute code. Use the same "
                   "scikit-learn version that saved the file (see requirements.txt).")
        for w in model.load_warnings:
            st.warning(w)


# --------------------------------------------------------------------------- #
# Sidebar and entry point
# --------------------------------------------------------------------------- #
def sidebar(model: fc.LoadedModel) -> fc.Thresholds:
    with st.sidebar:
        st.markdown('<div class="brand">OUT<span>LIER</span></div><div class="subtle">Financial Fraud Detection</div>',
                    unsafe_allow_html=True)
        st.write("")
        st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        st.markdown("**Risk thresholds**")
        st.slider("Medium risk from", 0.01, 0.98, step=0.01, key="th_med",
                  help="Scores at or above this value are Medium risk (review band).")
        st.slider("High risk / predicted fraud from", 0.02, 0.99, step=0.01, key="th_high",
                  help="Scores at or above this value are High risk and counted as predicted fraud. 0.50 is the model's default.")
        ss = st.session_state
        med = round(min(ss.th_med, ss.th_high - 0.01), 2)
        if med != ss.th_med:
            st.caption(f"Medium threshold capped at {med:.2f} (must be below High).")
        st.caption("Configurable parameters, not universal fraud definitions.")
        st.divider()
        st.caption(f"Model: {model.classifier_name} | scikit-learn {model.sklearn_version} | sha256 {model.sha256[:10]}")
        if model.load_warnings:
            st.warning("Library version mismatch detected. See Model > Pipeline.")
    return fc.Thresholds(medium=med, high=ss.th_high)


def main() -> None:
    init_state()
    try:
        model = get_model()
    except fc.ModelError as exc:
        st.error(str(exc))
        st.markdown(f"Place `{fc.MODEL_PATH.name}` (saved with `joblib.dump(pipeline, ...)` from your notebook) in "
                    f"`{fc.BASE_DIR}` and reload.")
        st.stop()
    th = sidebar(model)
    if st.session_state.monitor is None:
        init_monitor(model)
    {"Overview": page_overview, "Single prediction": page_single, "Bulk prediction": page_bulk,
     "Analytics": page_analytics, "Model & explainability": page_model}[st.session_state.page](model, th)


main()