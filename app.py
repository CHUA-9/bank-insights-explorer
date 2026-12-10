"""Bank Insights Explorer, the analytical application for AIT403 Task C.

Start it from this folder with:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from topic_model import TopicModel

st.set_page_config(page_title="Bank Insights Explorer", page_icon=":material/insights:", layout="wide")
alt.data_transformers.disable_max_rows()

DATA = Path(__file__).parent / "data"

# Colours: one blue for single series, grey for the comparison group,
# a tested colour blind safe order for the five segments
BLUE, ORANGE, GREY, LIGHT_GREY = "#257de0", "#f47230", "#9c9c9c", "#d4d4d4"
INK, INK2 = "#191919", "#666666"
SEGMENT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
SEGMENT_SHAPES = ["circle", "square", "triangle-up", "diamond", "triangle-down"]

AGE_BINS = [16, 25, 35, 45, 55, 65, 100]
AGE_LABELS = ["17 to 25", "26 to 35", "36 to 45", "46 to 55", "56 to 65", "66 and over"]
MONTHS = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAYS = ["mon", "tue", "wed", "thu", "fri"]
CALLS = [str(i) for i in range(1, 10)] + ["10+"]
EURIBOR_LABELS = ["below 1", "1 to 2", "2 to 4.5", "above 4.5"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------------------------------------------------------- data

@st.cache_data
def load_bank():
    bank = pd.read_parquet(DATA / "bank_clusters.parquet")
    bank["age_group"] = pd.cut(bank["age"], bins=AGE_BINS, labels=AGE_LABELS)
    bank["month"] = pd.Categorical(bank["month"].astype(str), categories=MONTHS, ordered=True)
    bank["day_of_week"] = pd.Categorical(bank["day_of_week"].astype(str), categories=DAYS, ordered=True)
    calls = bank["campaign"].clip(upper=10).astype(int).astype(str).replace({"10": "10+"})
    bank["calls"] = pd.Categorical(calls, categories=CALLS, ordered=True)
    bank["euribor_band"] = pd.cut(bank["euribor3m"], bins=[0, 1, 2, 4.5, 5.1], labels=EURIBOR_LABELS)
    bank["poutcome"] = bank["poutcome"].astype(str).replace({"nonexistent": "not contacted before"})
    bank["education"] = bank["education"].astype(str).str.replace(".", " ", regex=False)
    bank["outcome"] = np.where(bank["subscribed"] == 1, "Subscribed", "Did not subscribe")
    bank["segment"] = bank["cluster"].astype(str) + ". " + bank["cluster_label"].astype(str)
    return bank


@st.cache_data
def load_table(name):
    return pd.read_csv(DATA / f"{name}.csv")


@st.cache_data
def load_complaints():
    comp = pd.read_parquet(DATA / "complaint_topics.parquet")
    comp["Date received"] = pd.to_datetime(comp["Date received"])
    comp["month_no"] = comp["Date received"].dt.month
    comp["relief"] = (comp["Company response to consumer"] == "Closed with monetary relief").astype(int)
    comp["topic_name"] = "T" + comp["topic"].astype(str) + ". " + comp["topic_label"].astype(str)
    return comp


@st.cache_resource
def load_model():
    return TopicModel(DATA)


def topic_names():
    summary = load_table("topic_summary")
    return {int(t): f"T{t}. {lab}" for t, lab in zip(summary["topic"], summary["label"])}


# ---------------------------------------------------------------- chart helpers

def styled(chart):
    return (chart.configure(font="Segoe UI, system-ui, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(gridColor="#e7e7e7", domainColor="#c2c2c2", tickColor="#c2c2c2", labelColor=INK2,
                            titleColor=INK2, labelFontSize=12, titleFontSize=12, titleFontWeight="normal",
                            labelLimit=320)
            .configure_legend(labelColor=INK2, titleColor=INK2, labelFontSize=12, titleFontSize=12,
                              orient="top", labelLimit=320)
            .configure_title(color=INK, fontSize=15, fontWeight=600, anchor="start", subtitleColor=INK2,
                             subtitleFontSize=12, offset=12))


def show(chart):
    st.altair_chart(styled(chart), width="stretch", theme=None)


def title(text, subtitle=None):
    return alt.TitleParams(text, subtitle=subtitle) if subtitle else alt.TitleParams(text)


def value_labels(data, cat_enc, val, fmt=".1f", horizontal=True):
    """Value at the end of each bar, with a white halo so a reference line never hides it."""
    if horizontal:
        enc = dict(y=cat_enc, x=f"{val}:Q")
        place = dict(align="left", dx=5)
    else:
        enc = dict(x=cat_enc, y=f"{val}:Q")
        place = dict(align="center", dy=-9)
    enc["text"] = alt.Text(f"{val}:Q", format=fmt)
    halo = alt.Chart(data).mark_text(fontSize=12, stroke="white", strokeWidth=4, strokeJoin="round",
                                     **place).encode(**enc)
    text = alt.Chart(data).mark_text(fontSize=12, color=INK2, **place).encode(**enc)
    return alt.layer(halo, text)


def headroom(values, extra=1.18):
    return alt.Scale(domain=[0, float(np.nanmax(values)) * extra])


def rate_bars(df, col, label, order=None, overall=None, highlight=None, colors=None):
    """Horizontal bars of the subscription rate for each group, with the overall rate as a dashed line."""
    g = df.groupby(col, observed=True)["subscribed"].agg(rate="mean", clients="size").reset_index()
    g["rate"] = g["rate"] * 100
    g[col] = g[col].astype(str)
    if order is None:
        order = g.sort_values("rate", ascending=False)[col].tolist()
    y = alt.Y(f"{col}:N", sort=order, title=None)
    if colors is not None:
        color = alt.Color(f"{col}:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())), legend=None)
    elif highlight is not None:
        color = alt.condition(alt.datum[col] == highlight, alt.value(BLUE), alt.value(LIGHT_GREY))
    else:
        color = alt.value(BLUE)
    tooltip = [alt.Tooltip(f"{col}:N", title=label), alt.Tooltip("rate:Q", title="Subscription rate (%)", format=".1f"),
               alt.Tooltip("clients:Q", title="Clients", format=",")]
    bars = alt.Chart(g).mark_bar(cornerRadiusEnd=4, size=18).encode(
        y=y, x=alt.X("rate:Q", title="Subscription rate (%)", scale=headroom(g["rate"])), color=color,
        tooltip=tooltip)
    layers = [bars]
    if overall is not None:
        rule = alt.Chart(pd.DataFrame({"rate": [overall * 100]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(
            x="rate:Q", tooltip=[alt.Tooltip("rate:Q", title="All clients (%)", format=".1f")])
        layers.append(rule)
    layers.append(value_labels(g, y, "rate"))
    # In Streamlit the height includes the title and axes, so add room for them
    return alt.layer(*layers).properties(height=30 * len(g) + 95)


def compare_bars(df, cat, value, group, order, colors, value_title, horizontal=True):
    """Grouped bars that compare one group with all clients or all complaints."""
    groups = list(colors)
    scale = alt.Scale(domain=groups, range=list(colors.values()))
    tooltip = [alt.Tooltip(f"{cat}:N", title=cat.capitalize()), alt.Tooltip(f"{group}:N", title="Group"),
               alt.Tooltip(f"{value}:Q", title=value_title, format=".1f")]
    if horizontal:
        chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3, size=10).encode(
            y=alt.Y(f"{cat}:N", sort=order, title=None), yOffset=alt.YOffset(f"{group}:N", sort=groups),
            x=alt.X(f"{value}:Q", title=value_title), color=alt.Color(f"{group}:N", scale=scale, title=None),
            tooltip=tooltip)
        return chart.properties(height=36 * df[cat].nunique() + 120)
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3, size=12).encode(
        x=alt.X(f"{cat}:N", sort=order, title=None,
                axis=alt.Axis(labelAngle=0, labelExpr="upper(slice(datum.label, 0, 1)) + slice(datum.label, 1)")),
        xOffset=alt.XOffset(f"{group}:N", sort=groups), y=alt.Y(f"{value}:Q", title=value_title),
        color=alt.Color(f"{group}:N", scale=scale, title=None), tooltip=tooltip)
    return chart.properties(height=300)


def numbers_expander(df, label="Show the numbers behind the chart"):
    with st.expander(label):
        st.dataframe(df, hide_index=True)


# ---------------------------------------------------------------- pages

def page_home():
    bank, comp = load_bank(), load_complaints()
    st.title("Bank Insights Explorer")
    st.caption("AIT403 Advanced Data Analysis, interactive companion to the Task A and Task B notebooks")
    st.write(
        "This app brings the results of both notebooks together in one place. Use it to explore who answers a bank "
        "marketing campaign, which client segments respond best, and what customers complain about when they "
        "contact the US consumer finance regulator about their checking and savings accounts."
    )
    cols = st.columns(5)
    cols[0].metric("Clients analysed", f"{len(bank):,}", border=True)
    cols[1].metric("Subscription rate", f"{bank['subscribed'].mean():.1%}", border=True)
    cols[2].metric("Client segments", bank["cluster"].nunique(), border=True)
    cols[3].metric("Complaints analysed", f"{len(comp):,}", border=True)
    cols[4].metric("Complaint topics", comp["topic"].nunique(), border=True)

    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Task A, bank telemarketing")
        st.write(
            "Phone calls made by a Portuguese bank between 2008 and 2010 to sell a term deposit. "
            "Each row is one client with personal details, call history and the economic climate at the time."
        )
        st.markdown(
            "- **Campaign explorer** filters clients and shows the subscription rate for any group\n"
            "- **PCA** shows how eight numerical variables reduce to five components\n"
            "- **Client segments** profiles the five K Means clusters and lets you download them"
        )
    with right.container(border=True):
        st.subheader("Task B, customer complaints")
        st.write(
            "Complaints about checking and savings accounts sent to the Consumer Financial Protection Bureau "
            "in 2023, each with the customer's own written story."
        )
        st.markdown(
            "- **Complaint topics** explores the 13 NMF topics, their terms, trends and outcomes\n"
            "- **Topic finder** scores any new complaint text against the same topics\n"
            "- **Findings** lists the main findings with evidence and recommendations"
        )
    st.caption(
        "Sources. UCI Machine Learning Repository, Bank Marketing data set (archive.ics.uci.edu/dataset/222/bank+marketing). "
        "CFPB Consumer Complaint Database (www.consumerfinance.gov/data-research/consumer-complaints) through the "
        "public mirror at huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints."
    )


def page_explorer():
    bank = load_bank()
    overall = bank["subscribed"].mean()
    st.title("Campaign explorer")
    st.write("Choose a group of clients with the filters. Every number and chart below updates to that group.")

    f = st.columns([2.2, 1.2, 1, 1.2, 1.2])
    jobs = f[0].multiselect("Job", sorted(bank["job"].astype(str).unique()), placeholder="All jobs")
    ages = f[1].slider("Age", int(bank["age"].min()), int(bank["age"].max()), (17, 98))
    contact = f[2].multiselect("Contact type", ["cellular", "telephone"], placeholder="Both types")
    prev = f[3].multiselect("Previous campaign", ["success", "failure", "not contacted before"],
                            placeholder="Any outcome")
    months = f[4].multiselect("Month of contact", MONTHS, placeholder="All months")

    sel = bank[bank["age"].between(*ages)]
    if jobs:
        sel = sel[sel["job"].isin(jobs)]
    if contact:
        sel = sel[sel["contact"].isin(contact)]
    if prev:
        sel = sel[sel["poutcome"].isin(prev)]
    if months:
        sel = sel[sel["month"].isin(months)]
    if sel.empty:
        st.warning("No clients match these filters. Remove a filter to see results.")
        return

    rate = sel["subscribed"].mean()
    filtered = len(sel) < len(bank)
    m = st.columns(4)
    m[0].metric(f"Clients in the group ({len(sel) / len(bank):.0%} of all)", f"{len(sel):,}", border=True)
    m[1].metric("Clients who subscribed", f"{int(sel['subscribed'].sum()):,}", border=True)
    m[2].metric("Subscription rate", f"{rate:.1%}",
                f"{(rate - overall) * 100:+.1f} points vs all clients" if filtered else None, border=True)
    m[3].metric("Average calls in this campaign", f"{sel['campaign'].mean():.1f}", border=True)

    dims = {"Job": ("job", None), "Age group": ("age_group", AGE_LABELS), "Month of contact": ("month", MONTHS),
            "Calls in this campaign": ("calls", CALLS), "Previous campaign outcome": ("poutcome", None),
            "Contact type": ("contact", None), "Euribor 3 month rate (%)": ("euribor_band", EURIBOR_LABELS),
            "Education": ("education", None), "Marital status": ("marital", None), "Day of the week": ("day_of_week", DAYS)}
    numeric = {"Age (years)": "age", "Calls in this campaign": "campaign", "Call duration (seconds)": "duration",
               "Euribor 3 month rate (%)": "euribor3m", "Consumer confidence index": "cons.conf.idx"}

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        dim_label = st.selectbox("Break the subscription rate down by", list(dims))
        col, order = dims[dim_label]
        chart = rate_bars(sel, col, dim_label, order=order, overall=overall).properties(
            title=title(f"Subscription rate by {dim_label.lower()}", "Dashed line is the rate for all clients (11.3%)"))
        show(chart)
    with right:
        num_label = st.selectbox("Compare subscribers and non subscribers on", list(numeric))
        ncol = numeric[num_label]
        data = sel[[ncol, "outcome"]]
        if ncol == "campaign":
            data = data.assign(campaign=data["campaign"].clip(upper=12))
            edges = np.arange(0.5, 13.5, 1)
        else:
            data = data[data[ncol] <= bank[ncol].quantile(0.995)]
            edges = np.histogram_bin_edges(bank[ncol][bank[ncol] <= bank[ncol].quantile(0.995)], bins=30)
        rows = []
        for outcome, part in data.groupby("outcome"):
            counts, _ = np.histogram(part[ncol], bins=edges)
            rows.append(pd.DataFrame({"value": (edges[:-1] + edges[1:]) / 2,
                                      "share": counts / max(counts.sum(), 1) * 100, "outcome": outcome}))
        long = pd.concat(rows)
        dist = alt.Chart(long).mark_line(strokeWidth=2, interpolate="step").encode(
            x=alt.X("value:Q", title=num_label),
            y=alt.Y("share:Q", title="Share of the group (%)"),
            color=alt.Color("outcome:N", title=None,
                            scale=alt.Scale(domain=["Subscribed", "Did not subscribe"], range=[BLUE, GREY])),
            tooltip=[alt.Tooltip("outcome:N", title="Group"), alt.Tooltip("value:Q", title=num_label, format=".1f"),
                     alt.Tooltip("share:Q", title="Share of the group (%)", format=".1f")],
        ).properties(height=330, title=title(f"{num_label} for each outcome",
                                             "Each line adds up to 100% so the two groups can be compared"))
        show(dist)

    table = (sel.groupby(col, observed=True)["subscribed"].agg(["size", "sum", "mean"]).reset_index()
             .rename(columns={col: dim_label, "size": "Clients", "sum": "Subscribed", "mean": "Subscription rate"}))
    table["Subscription rate"] = (table["Subscription rate"] * 100).round(1)
    numbers_expander(table)
    st.download_button("Download the clients in this group as CSV", sel.drop(columns=["outcome"]).to_csv(index=False),
                       file_name="selected_clients.csv", mime="text/csv", icon=":material/download:")


def page_pca():
    bank = load_bank()
    var = load_table("pca_variance").rename(columns={"Unnamed: 0": "component"})
    load = load_table("pca_loadings").rename(columns={"Unnamed: 0": "variable"})
    kept = 5
    st.title("Principal component analysis")
    st.write(
        "Eight numerical variables (age, calls this campaign, calls before, and five economic indicators) were "
        "scaled and reduced with PCA. Five components keep more than 90% of the information."
    )
    m = st.columns(4)
    m[0].metric("Variables in the PCA", "8", border=True)
    m[1].metric("Components kept", kept, border=True)
    m[2].metric("Variance kept by five components", f"{var['Cumulative explained variance'].iloc[kept - 1]:.1%}",
                border=True)
    m[3].metric("Variance in PC1 alone", f"{var['Explained variance ratio'].iloc[0]:.1%}", border=True)

    var["pct"] = var["Explained variance ratio"] * 100
    var["cum"] = var["Cumulative explained variance"] * 100
    var["kept"] = np.where(np.arange(len(var)) < kept, "Kept", "Dropped")
    left, right = st.columns(2, gap="large")
    with left:
        scree = alt.Chart(var).mark_bar(cornerRadiusEnd=4, size=26).encode(
            x=alt.X("component:N", title=None, axis=alt.Axis(labelAngle=0), sort=None),
            y=alt.Y("Explained variance (eigenvalue):Q", title="Eigenvalue"),
            color=alt.Color("kept:N", scale=alt.Scale(domain=["Kept", "Dropped"], range=[BLUE, LIGHT_GREY]), title=None),
            tooltip=["component", alt.Tooltip("Explained variance (eigenvalue):Q", title="Eigenvalue", format=".3f"),
                     alt.Tooltip("pct:Q", title="Variance explained (%)", format=".1f")])
        rule = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(y="y:Q")
        show((scree + rule).properties(height=300, title=title("Scree plot", "Dashed line is an eigenvalue of 1")))
    with right:
        xenc = alt.X("component:N", title=None, axis=alt.Axis(labelAngle=0), sort=None)
        line = alt.Chart(var).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=BLUE)).encode(
            x=xenc, y=alt.Y("cum:Q", title="Cumulative variance explained (%)", scale=alt.Scale(domain=[0, 108])),
            tooltip=["component", alt.Tooltip("cum:Q", title="Cumulative (%)", format=".1f")])
        rule = alt.Chart(pd.DataFrame({"y": [90]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(y="y:Q")
        show(alt.layer(rule, line, value_labels(var, xenc, "cum", horizontal=False)).properties(
            height=300, title=title("Cumulative variance", "Dashed line is the 90% target")))

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        long = load.melt("variable", var_name="component", value_name="loading")
        order = load["variable"].tolist()
        enc = dict(x=alt.X("component:N", title=None, axis=alt.Axis(orient="top", labelAngle=0)),
                   y=alt.Y("variable:N", title=None, sort=order))
        heat = alt.Chart(long).mark_rect(cornerRadius=2).encode(
            **enc, color=alt.Color("loading:Q", title="Loading",
                                   scale=alt.Scale(domain=[-1, 0, 1], range=["#1757ac", "#efefef", "#c9302c"])),
            tooltip=["variable", "component", alt.Tooltip("loading:Q", format=".2f")])
        text = alt.Chart(long).mark_text(fontSize=12).encode(
            **enc, text=alt.Text("loading:Q", format=".2f"),
            color=alt.condition("abs(datum.loading) > 0.55", alt.value("white"), alt.value(INK)))
        show((heat + text).properties(height=330, title=title("Loadings", "How strongly each variable shapes each component")))
        st.markdown(
            "**PC1** economic climate (Euribor, employment, prices)  \n**PC2** age and consumer confidence  \n"
            "**PC3** calls in this campaign  \n**PC4** confidence against age  \n**PC5** calls before this campaign"
        )
    with right:
        pcs = [f"PC{i}" for i in range(1, kept + 1)]
        c = st.columns(3)
        xpc = c[0].selectbox("Horizontal axis", pcs, index=0)
        ypc = c[1].selectbox("Vertical axis", pcs, index=1)
        colour_by = c[2].selectbox("Colour points by", ["Outcome", "Segment"])
        sample = bank.sample(5000, random_state=42)
        if colour_by == "Outcome":
            color = alt.Color("outcome:N", title=None,
                              scale=alt.Scale(domain=["Subscribed", "Did not subscribe"], range=[BLUE, LIGHT_GREY]))
            shape = alt.value("circle")
            sample = sample.sort_values("subscribed")
        else:
            segs = sorted(bank["segment"].unique())
            color = alt.Color("segment:N", title=None, scale=alt.Scale(domain=segs, range=SEGMENT_COLORS),
                              legend=alt.Legend(columns=2))
            shape = alt.Shape("segment:N", title=None, scale=alt.Scale(domain=segs, range=SEGMENT_SHAPES))
        scatter = alt.Chart(sample).mark_point(filled=True, size=22, opacity=0.6).encode(
            x=alt.X(f"{xpc}:Q", title=xpc), y=alt.Y(f"{ypc}:Q", title=ypc), color=color, shape=shape,
            tooltip=[alt.Tooltip("segment:N", title="Segment"), "outcome", "age", "job",
                     alt.Tooltip(f"{xpc}:Q", format=".2f"), alt.Tooltip(f"{ypc}:Q", format=".2f")])
        show(scatter.properties(height=420, title=title(f"Clients on {xpc} and {ypc}", "Random sample of 5,000 clients")))

    bank = bank.assign(decile=pd.qcut(bank["PC1"].rank(method="first"), 10, labels=[str(i) for i in range(1, 11)]))
    dec = bank.groupby("decile", observed=True)["subscribed"].agg(rate="mean", clients="size").reset_index()
    dec["rate"] = dec["rate"] * 100
    xenc = alt.X("decile:N", sort=[str(i) for i in range(1, 11)], axis=alt.Axis(labelAngle=0),
                 title="PC1 decile (1 means the lowest interest rates and the weakest economy)")
    bars = alt.Chart(dec).mark_bar(cornerRadiusEnd=4, size=30, color=BLUE).encode(
        x=xenc, y=alt.Y("rate:Q", title="Subscription rate (%)", scale=headroom(dec["rate"], 1.12)),
        tooltip=["decile", alt.Tooltip("rate:Q", title="Subscription rate (%)", format=".1f"),
                 alt.Tooltip("clients:Q", format=",")])
    show(alt.layer(bars, value_labels(dec, xenc, "rate", horizontal=False)).properties(
        height=280, title=title("Subscription rate by PC1 decile",
                                "Clients contacted in a weak economy with low interest rates subscribed far more often")))


def page_segments():
    bank = load_bank()
    prof = load_table("cluster_profiles")
    ksel = load_table("kmeans_k_selection")
    overall = bank["subscribed"].mean()
    st.title("Client segments")
    st.write(
        "K Means with five clusters was run on the five PCA scores. Pick a segment to see who is in it, "
        "how often its clients subscribed and when they were called."
    )
    m = st.columns(4)
    m[0].metric("Segments", len(prof), border=True)
    m[1].metric("Silhouette score at k of 5", f"{ksel.loc[ksel['k'] == 5, 'silhouette'].iloc[0] + 1e-9:.3f}",
                border=True)
    m[2].metric("Best segment rate", f"{prof['subscription_rate'].max():.1%}", border=True)
    m[3].metric("Lowest segment rate", f"{prof['subscription_rate'].min():.1%}", border=True)

    names = {int(c): f"{c}. {lab}" for c, lab in zip(prof["cluster"], prof["cluster_label"])}
    pick = st.segmented_control("Segment", list(names), format_func=lambda c: names[c], default=5,
                                required=True)
    seg = bank[bank["cluster"] == pick]
    row = prof[prof["cluster"] == pick].iloc[0]
    color = SEGMENT_COLORS[pick - 1]

    with st.container(border=True):
        c = st.columns(5)
        c[0].metric(f"Clients ({len(seg) / len(bank):.1%} of all)", f"{len(seg):,}")
        c[1].metric("Subscription rate", f"{seg['subscribed'].mean():.1%}",
                    f"{(seg['subscribed'].mean() - overall) * 100:+.1f} points vs all")
        c[2].metric("Average age", f"{seg['age'].mean():.1f}")
        c[3].metric("Average calls this campaign", f"{seg['campaign'].mean():.2f}")
        c[4].metric("Contacted before", f"{seg['contacted_before'].mean():.0%}")
        st.caption(f"Most common jobs: {row['top_jobs']}. Busiest months: {row['busiest_months']}.")

    left, right = st.columns(2, gap="large")
    with left:
        sample = bank.sample(6000, random_state=42)
        sample["group"] = np.where(sample["cluster"] == pick, names[pick], "Other segments")
        sample = sample.sort_values("group", key=lambda s: s != "Other segments")
        scatter = alt.Chart(sample).mark_point(filled=True, size=20).encode(
            x=alt.X("PC1:Q", title="PC1 (economic climate)"), y=alt.Y("PC2:Q", title="PC2 (age and confidence)"),
            color=alt.Color("group:N", title=None, scale=alt.Scale(domain=[names[pick], "Other segments"],
                                                                   range=[color, LIGHT_GREY])),
            opacity=alt.condition(alt.datum.group == "Other segments", alt.value(0.35), alt.value(0.75)),
            tooltip=[alt.Tooltip("segment:N", title="Segment"), "age", "job", "outcome"])
        show(scatter.properties(height=380, title=title("Where the segment sits on PC1 and PC2",
                                                        "Random sample of 6,000 clients")))
    with right:
        seg_order = [names[c] for c in sorted(names)]
        chart = rate_bars(bank, "segment", "Segment", order=seg_order, overall=overall,
                          colors=dict(zip(seg_order, SEGMENT_COLORS)))
        show(chart.properties(height=260, title=title("Subscription rate by segment",
                                                      "Dashed line is the rate for all clients")))

    st.subheader(f"How segment {pick} differs from the average client")
    measures = {"Age": "age", "Calls this campaign": "campaign", "Calls before": "previous",
                "Contacted before": "contacted_before", "Euribor 3 month rate": "euribor3m",
                "Employees (thousands)": "nr.employed", "Consumer confidence": "cons.conf.idx",
                "Consumer price index": "cons.price.idx", "Call duration (seconds)": "duration"}
    diff = pd.DataFrame({
        "measure": list(measures),
        "segment": [seg[v].mean() for v in measures.values()],
        "all": [bank[v].mean() for v in measures.values()],
        "z": [(seg[v].mean() - bank[v].mean()) / bank[v].std() for v in measures.values()],
    })
    diff["direction"] = np.where(diff["z"] >= 0, "Higher than average", "Lower than average")
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        bars = alt.Chart(diff).mark_bar(cornerRadiusEnd=4, size=16).encode(
            y=alt.Y("measure:N", sort=list(measures), title=None),
            x=alt.X("z:Q", title="Difference from the average client (in standard deviations)"),
            color=alt.Color("direction:N", title=None, scale=alt.Scale(domain=["Higher than average", "Lower than average"],
                                                                       range=[BLUE, ORANGE])),
            tooltip=["measure", alt.Tooltip("segment:Q", title="Segment mean", format=".2f"),
                     alt.Tooltip("all:Q", title="All clients mean", format=".2f"), alt.Tooltip("z:Q", format=".2f")])
        zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color="#c2c2c2").encode(x="z:Q")
        show((bars + zero).properties(height=320))
    with right:
        month_mix = pd.DataFrame({
            "month": MONTHS,
            names[pick]: seg["month"].value_counts(normalize=True).reindex(MONTHS).fillna(0).values * 100,
            "All clients": bank["month"].value_counts(normalize=True).reindex(MONTHS).fillna(0).values * 100,
        }).melt("month", var_name="group", value_name="share")
        show(compare_bars(month_mix, "month", "share", "group", MONTHS, {names[pick]: color, "All clients": LIGHT_GREY},
                          "Share of clients (%)", horizontal=False).properties(
            height=320, title=title("Month of contact", "Compared with all clients")))

    jobs = bank["job"].astype(str).value_counts().index.tolist()
    job_mix = pd.DataFrame({
        "job": jobs,
        names[pick]: seg["job"].astype(str).value_counts(normalize=True).reindex(jobs).fillna(0).values * 100,
        "All clients": bank["job"].astype(str).value_counts(normalize=True).reindex(jobs).fillna(0).values * 100,
    }).melt("job", var_name="group", value_name="share")
    with st.expander("Job mix of the segment"):
        show(compare_bars(job_mix, "job", "share", "group", jobs, {names[pick]: color, "All clients": LIGHT_GREY},
                          "Share of clients (%)"))

    table = prof[["cluster", "cluster_label", "clients", "share", "subscription_rate", "age", "calls_this_campaign",
                  "contacted_before", "euribor3m", "cellular"]].copy()
    table["share"] = table["share"] * 100
    table["subscription_rate"] = table["subscription_rate"] * 100
    table["contacted_before"] = table["contacted_before"] * 100
    table["cellular"] = table["cellular"] * 100
    st.subheader("All segments")
    num = st.column_config.NumberColumn
    st.dataframe(table, hide_index=True, column_config={
        "cluster": num("Segment", format="%d", width=65),
        "cluster_label": st.column_config.TextColumn("Label", width=235),
        "clients": num("Clients", format="%d", width=65),
        "share": num("Share (%)", format="%.1f", width=75, help="Share of all clients"),
        "subscription_rate": st.column_config.ProgressColumn("Subscription rate (%)", format="%.1f", min_value=0,
                                                             max_value=50, width=140),
        "age": num("Age", format="%.1f", width=55, help="Average age"),
        "calls_this_campaign": num("Calls", format="%.2f", width=55, help="Average calls in this campaign"),
        "contacted_before": num("Called before (%)", format="%.0f", width=105,
                                help="Share contacted in an earlier campaign"),
        "euribor3m": num("Euribor (%)", format="%.2f", width=85, help="Average 3 month Euribor rate"),
        "cellular": num("Mobile (%)", format="%.0f", width=80, help="Share contacted on a mobile phone")})

    with st.expander("How the number of segments was chosen"):
        a, b = st.columns(2)
        base = alt.Chart(ksel).encode(x=alt.X("k:O", title="Number of clusters (k)", axis=alt.Axis(labelAngle=0)))
        rule = alt.Chart(pd.DataFrame({"k": [5]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="k:O")
        with a:
            show((base.mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=60, color=BLUE)).encode(
                y=alt.Y("inertia:Q", title="Inertia"), tooltip=["k", alt.Tooltip("inertia:Q", format=",.0f")]) + rule
                  ).properties(height=260, title=title("Elbow method", "The curve bends around k of 5")))
        with b:
            show((base.mark_line(color=ORANGE, strokeWidth=2, point=alt.OverlayMarkDef(size=60, color=ORANGE)).encode(
                y=alt.Y("silhouette:Q", title="Silhouette score", scale=alt.Scale(zero=False)),
                tooltip=["k", alt.Tooltip("silhouette:Q", format=".3f")]) + rule
                  ).properties(height=260, title=title("Silhouette score", "Sample of 20,000 clients")))

    d1, d2 = st.columns(2)
    d1.download_button(f"Download segment {pick} clients as CSV",
                       seg.drop(columns=["outcome"]).to_csv(index=False), file_name=f"segment_{pick}_clients.csv",
                       mime="text/csv", icon=":material/download:")
    d2.download_button("Download all clients with their segment as CSV", bank.drop(columns=["outcome"]).to_csv(index=False),
                       file_name="bank_marketing_clusters.csv", mime="text/csv", icon=":material/download:")


def page_topics():
    comp = load_complaints()
    summary = load_table("topic_summary")
    terms = load_table("topic_terms")
    tnames = topic_names()
    st.title("Complaint topics")
    st.write(
        "Non negative matrix factorisation found 13 topics in 15,106 complaint stories. "
        "Pick a topic to see its key terms, how it changed during 2023 and how complaints about it ended."
    )
    top = summary.sort_values("share of complaints", ascending=False).iloc[0]
    m = st.columns(4)
    m[0].metric("Complaints analysed", f"{len(comp):,}", border=True)
    m[1].metric("Topics", len(summary), border=True)
    m[2].metric(f"Largest topic (T{int(top['topic'])})", f"{top['share of complaints']:.1%}",
                help=tnames[int(top["topic"])], border=True)
    m[3].metric("Closed with money back", f"{comp['relief'].mean():.1%}", border=True)

    order = summary.sort_values("share of complaints", ascending=False)["topic"].astype(int).tolist()
    pick = st.selectbox("Topic", order, format_func=lambda t: tnames[t])
    pname = tnames[pick]
    sel = comp[comp["topic"] == pick]

    prev = summary.assign(name=summary["topic"].astype(int).map(tnames), share=summary["share of complaints"] * 100,
                          avg=summary["average share of each complaint"] * 100,
                          relief=summary["monetary relief rate"] * 100)
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        y = alt.Y("name:N", sort=[tnames[t] for t in order], title=None)
        bars = alt.Chart(prev).mark_bar(cornerRadiusEnd=4, size=16).encode(
            y=y, x=alt.X("share:Q", title="Share of complaints (%)", scale=headroom(prev["share"])),
            color=alt.condition(alt.datum.name == pname, alt.value(BLUE), alt.value(LIGHT_GREY)),
            tooltip=[alt.Tooltip("name:N", title="Topic"),
                     alt.Tooltip("complaints (dominant):Q", title="Complaints", format=","),
                     alt.Tooltip("share:Q", title="Share (%)", format=".1f"),
                     alt.Tooltip("avg:Q", title="Average share inside a complaint (%)", format=".1f"),
                     alt.Tooltip("coherence:Q", format=".3f"),
                     alt.Tooltip("relief:Q", title="Money back (%)", format=".1f")])
        show(alt.layer(bars, value_labels(prev, y, "share")).properties(
            height=430, title=title("How common is each topic", "Share of complaints where the topic is dominant")))
    with right:
        t_terms = terms[terms["topic"] == pick].sort_values("rank").head(12)
        bars = alt.Chart(t_terms).mark_bar(cornerRadiusEnd=4, size=16, color=BLUE).encode(
            y=alt.Y("term:N", sort=None, title=None), x=alt.X("weight:Q", title="Weight in the topic"),
            tooltip=["term", alt.Tooltip("weight:Q", format=".3f")])
        show(bars.properties(height=430, title=title("Top terms of the selected topic", "Single words and word pairs")))

    st.subheader(pname)
    left, right = st.columns(2, gap="large")
    with left:
        monthly = (comp.assign(is_topic=comp["topic"] == pick).groupby("month_no")["is_topic"].mean() * 100
                   ).reset_index(name="share")
        monthly["month"] = monthly["month_no"].map(lambda i: MONTH_NAMES[i - 1])
        avg = (comp["topic"] == pick).mean() * 100
        line = alt.Chart(monthly).mark_line(color=BLUE, strokeWidth=2,
                                            point=alt.OverlayMarkDef(size=70, color=BLUE)).encode(
            x=alt.X("month:N", sort=MONTH_NAMES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="Share of the month's complaints (%)", scale=alt.Scale(zero=True)),
            tooltip=["month", alt.Tooltip("share:Q", title="Share (%)", format=".1f")])
        rule = alt.Chart(pd.DataFrame({"y": [avg]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(y="y:Q")
        show((rule + line).properties(height=300, title=title("Trend during 2023",
                                                              f"Dashed line is the 2023 average ({avg:.1f}%)")))
    with right:
        issues = (sel["Issue"].astype(str).value_counts(normalize=True).head(6) * 100).reset_index()
        issues.columns = ["issue", "share"]
        yi = alt.Y("issue:N", sort=issues["issue"].tolist(), title=None)
        bars = alt.Chart(issues).mark_bar(cornerRadiusEnd=4, size=16, color=BLUE).encode(
            y=yi, x=alt.X("share:Q", title="Share of the topic's complaints (%)", scale=headroom(issues["share"])),
            tooltip=["issue", alt.Tooltip("share:Q", format=".1f")])
        show(alt.layer(bars, value_labels(issues, yi, "share")).properties(
            height=300, title=title("Issue the consumer chose on the CFPB form",
                                    "A check that the topic matches what people reported")))

    responses = comp["Company response to consumer"].astype(str).value_counts().index.tolist()
    mix = pd.DataFrame({
        "response": responses,
        "This topic": sel["Company response to consumer"].astype(str).value_counts(normalize=True)
        .reindex(responses).fillna(0).values * 100,
        "All complaints": comp["Company response to consumer"].astype(str).value_counts(normalize=True)
        .reindex(responses).fillna(0).values * 100,
    }).melt("response", var_name="group", value_name="share")
    c1, c2 = st.columns([1, 2.4], gap="large")
    c1.metric("Closed with money back", f"{sel['relief'].mean():.1%}",
              f"{(sel['relief'].mean() - comp['relief'].mean()) * 100:+.1f} points vs all complaints", border=True)
    c1.metric("Complaints in this topic", f"{len(sel):,}", border=True)
    with c2:
        show(compare_bars(mix, "response", "share", "group", responses,
                          {"This topic": BLUE, "All complaints": LIGHT_GREY}, "Share of complaints (%)").properties(
            title=title("How the bank closed the complaints")))

    st.subheader("Example complaints")
    word = st.text_input("Search the stories for a word", placeholder="for example fee, bonus or closed")
    ex = sel.copy()
    ex["topic share"] = ex[f"topic_{pick}_share"] * 100
    if word:
        ex = ex[ex["excerpt"].str.contains(word, case=False, na=False)]
    st.caption(f"{len(ex):,} complaints shown, strongest examples first")
    st.dataframe(ex.sort_values("topic share", ascending=False)[
        ["Date received", "Sub-product", "Issue", "Company response to consumer", "topic share", "excerpt"]].head(200),
        hide_index=True, column_config={
            "Date received": st.column_config.DateColumn("Date", format="D MMM YYYY"),
            "Company response to consumer": "Outcome",
            "topic share": st.column_config.NumberColumn("Topic share (%)", format="%.0f"),
            "excerpt": st.column_config.TextColumn("Start of the complaint", width="large")})
    st.download_button(f"Download the complaints about {pname} as CSV", sel.to_csv(index=False),
                       file_name=f"topic_{pick}_complaints.csv", mime="text/csv", icon=":material/download:")


EXAMPLES = {
    "Overdraft fees": "I was charged three overdraft fees in one day even though my paycheck was deposited that "
                      "morning. When I called the bank they refused to refund the fees and said the deposit was "
                      "processed after the charges.",
    "Account closed": "The bank closed my checking account without any warning and is still holding my remaining "
                      "balance. I have called many times and nobody can tell me when I will get my money back.",
    "Missing bonus": "I opened a new savings account to get the advertised 300 dollar bonus. I met every requirement "
                     "including the direct deposit but the bonus was never paid into my account.",
    "Card fraud": "Someone used my debit card for purchases I did not make. I filed a dispute with the bank but "
                  "the claim was denied after two weeks and the money was not returned.",
}


def set_example():
    choice = st.session_state.get("example")
    if choice:
        st.session_state["finder_text"] = EXAMPLES[choice]


def page_finder():
    model = load_model()
    comp = load_complaints()
    tnames = topic_names()
    st.title("Topic finder")
    st.write(
        "Paste or type a complaint. The app cleans it with the same rules as the Task B notebook, turns it into TF-IDF "
        "weights and finds the mix of the 13 topics that explains it best."
    )
    st.pills("Try an example", list(EXAMPLES), key="example", on_change=set_example)
    text = st.text_area("Complaint text", key="finder_text", height=140,
                        placeholder="Describe the problem with the bank account in your own words")
    if not text.strip():
        st.info("Type a complaint or choose an example to see its topics.")
        return

    tokens, x, w, shares = model.score(text)
    if w.sum() == 0:
        st.warning("None of the words in this text are in the topic model vocabulary, so no topic can be found.")
        return
    best = int(np.argmax(shares)) + 1
    m = st.columns([2.6, 1, 1])
    m[0].metric("Most likely topic", tnames[best], border=True)
    m[1].metric("Share of the text", f"{shares[best - 1]:.0%}", border=True)
    m[2].metric("Meaningful words", len(tokens), border=True)
    if len(tokens) < model.min_words:
        st.caption(f"The Task B notebook only modelled complaints with at least {model.min_words} meaningful words, "
                   "so treat short texts with care.")

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        res = pd.DataFrame({"topic": [tnames[t] for t in range(1, len(shares) + 1)], "share": shares * 100})
        res = res.sort_values("share", ascending=False)
        y = alt.Y("topic:N", sort=res["topic"].tolist(), title=None)
        bars = alt.Chart(res).mark_bar(cornerRadiusEnd=4, size=16).encode(
            y=y, x=alt.X("share:Q", title="Share of the text (%)", scale=headroom(res["share"], 1.12)),
            color=alt.condition(alt.datum.topic == tnames[best], alt.value(BLUE), alt.value(LIGHT_GREY)),
            tooltip=["topic", alt.Tooltip("share:Q", format=".1f")])
        show(alt.layer(bars, value_labels(res[res["share"] >= 1], y, "share", fmt=".0f")).properties(
            height=430, title=title("Topic mix of the text", "Share of the text explained by each topic")))
    with right:
        st.markdown("**Words that point to this topic**")
        pushes = model.top_terms_for(x, best)
        if pushes:
            st.dataframe(pd.DataFrame(pushes, columns=["term", "weight"]), hide_index=True,
                         column_config={"term": "Term", "weight": st.column_config.ProgressColumn(
                             "Contribution", format="%.3f", min_value=0, max_value=float(pushes[0][1]))})
        st.markdown("**Cleaned text used by the model**")
        st.code(" ".join(tokens), language=None, wrap_lines=True)

    st.subheader("Similar complaints in the data")
    share_cols = [f"topic_{t}_share" for t in range(1, len(shares) + 1)]
    S = comp[share_cols].to_numpy()
    sims = S @ shares / (np.linalg.norm(S, axis=1) * np.linalg.norm(shares) + 1e-12)
    near = comp.assign(similarity=sims).nlargest(5, "similarity")
    st.dataframe(near[["Date received", "topic_name", "Company response to consumer", "similarity", "excerpt"]],
                 hide_index=True, column_config={
                     "Date received": st.column_config.DateColumn("Date", format="D MMM YYYY"),
                     "topic_name": "Topic", "Company response to consumer": "Outcome",
                     "similarity": st.column_config.NumberColumn("Similarity", format="%.3f"),
                     "excerpt": st.column_config.TextColumn("Start of the complaint", width="large")})


FINDINGS_A = [
    ("Timing and the economy matter more than who is called",
     "Clients called when the Euribor rate was below 1% subscribed 45.7% of the time, against 4.8% when it was above "
     "4.5%. PC1, which measures this economic climate, splits clients from 34.3% in its lowest decile to about 5% in "
     "the top half.",
     "Plan the size and budget of each campaign around the interest rate cycle. Push hardest when rates are low and, "
     "when rates are high, call only the warm leads in segments 4 and 5."),
    ("Calling the same client again and again wastes effort",
     "The rate falls from 13.0% after one call to 4.1% after eight or more calls. Segment 1 received 5.5 calls per "
     "client on average and converted only 4.8%.",
     "Cap the campaign at three calls per client and move the saved time to clients who have never been called."),
    ("A past success is the strongest single sign of a future sale",
     "Clients whose previous campaign ended in success subscribed 65.1% of the time, against 8.8% for clients never "
     "contacted before. Segment 4 (23.6%) and segment 5 (41.4%) hold most of these returning clients.",
     "Keep a priority list of past subscribers and segments 4 and 5 and call them first in every campaign."),
    ("Students, retired clients and mobile phones respond best",
     "Students subscribed 31.4% and retired clients 25.3% of the time, and clients aged 66 and over 46.9%. Mobile "
     "contact reached 14.7%, against 5.2% for landlines.",
     "Design offers for younger and older clients, and collect and use mobile numbers wherever possible."),
]
FINDINGS_B = [
    ("Getting money in and out is the biggest source of complaints",
     "Closed accounts, deposit holds, missing money and transfers together make up 34.1% of complaints. Customer "
     "service is the largest single topic at 13.6% and grew from 11% of complaints in January to 13% to 16% later "
     "in the year.",
     "Explain hold and closure decisions in writing with a clear date when the money will be released, and track "
     "first contact resolution in the contact centre."),
    ("Fraud and disputes are rising and rarely end with money back",
     "Disputed transactions grew from 8.9% of complaints in January to 12% to 15% later in 2023. Only 3.5% of "
     "identity theft complaints and 18.3% of disputes ended with money back.",
     "Review how disputes are investigated, give provisional credit while a claim is open and add stronger identity "
     "checks when accounts are opened."),
    ("Fees and bonus offers are often settled with money back",
     "Bonus offer complaints ended with money back 35.0% of the time and ATM complaints 31.7%, against 15.6% "
     "overall. Overdraft complaints peaked at 18.8% of all complaints in January.",
     "Write bonus terms in plain language and pay qualifying bonuses automatically. Check fee rules before busy "
     "periods such as the new year."),
]


def page_findings():
    st.title("Findings and recommendations")
    st.write("Each card follows the same pattern. The finding, the evidence from the analysis, then what the bank "
             "should do about it.")
    for heading, items in [("Bank marketing campaign (Task A)", FINDINGS_A), ("Customer complaints (Task B)", FINDINGS_B)]:
        st.subheader(heading)
        cols = st.columns(2, gap="medium")
        for i, (finding, evidence, action) in enumerate(items):
            with cols[i % 2].container(border=True):
                st.markdown(f"**{finding}**")
                st.markdown(f":gray[Evidence]  \n{evidence}")
                st.markdown(f":blue[Recommendation]  \n{action}")


pages = {
    "Overview": [st.Page(page_home, title="Home", icon=":material/home:", default=True)],
    "Task A, bank marketing": [
        st.Page(page_explorer, title="Campaign explorer", icon=":material/query_stats:", url_path="explorer"),
        st.Page(page_pca, title="PCA", icon=":material/scatter_plot:", url_path="pca"),
        st.Page(page_segments, title="Client segments", icon=":material/groups:", url_path="segments"),
    ],
    "Task B, complaints": [
        st.Page(page_topics, title="Complaint topics", icon=":material/topic:", url_path="topics"),
        st.Page(page_finder, title="Topic finder", icon=":material/manage_search:", url_path="finder"),
    ],
    "Task D": [st.Page(page_findings, title="Findings", icon=":material/lightbulb:", url_path="findings")],
}
st.navigation(pages).run()
