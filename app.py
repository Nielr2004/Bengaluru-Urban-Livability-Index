import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from folium.plugins import MarkerCluster
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Bengaluru Urban Livability Index",
    layout="wide",
)

PALETTE = {
    "good": "#2E7D32",
    "moderate": "#F9A825",
    "poor": "#C62828",
    "neutral": "#455A64",
}

TIER_COLORS = {
    "High": PALETTE["good"],
    "Medium": PALETTE["moderate"],
    "Low": PALETTE["poor"],
}

SCORE_CMAP = LinearSegmentedColormap.from_list(
    "livability_score",
    [PALETTE["poor"], PALETTE["moderate"], PALETTE["good"]],
)

SCORE_COLUMNS = [
    "Air Quality Score",
    "Green Cover Score",
    "Healthcare Score",
    "Transit Score",
    "Congestion Score",
]


@st.cache_data
def load_data():
    neighborhoods = [
        ["Jayanagar", 82, 29, 8.6, 8.1, 52, 12.9250, 77.5938],
        ["Indiranagar", 95, 18, 8.2, 8.8, 70, 12.9784, 77.6408],
        ["Koramangala", 102, 16, 8.7, 7.6, 78, 12.9352, 77.6245],
        ["Whitefield", 116, 14, 7.5, 6.7, 83, 12.9698, 77.7500],
        ["HSR Layout", 90, 22, 7.8, 7.2, 66, 12.9116, 77.6389],
        ["Electronic City", 108, 20, 6.7, 6.2, 74, 12.8452, 77.6602],
        ["BTM Layout", 99, 15, 7.4, 7.4, 72, 12.9166, 77.6101],
        ["Rajajinagar", 92, 21, 8.1, 8.0, 64, 12.9915, 77.5546],
        ["Yelahanka", 74, 33, 6.5, 6.4, 45, 13.1007, 77.5963],
        ["Hebbal", 88, 24, 7.2, 7.1, 68, 13.0358, 77.5970],
    ]

    columns = [
        "Neighborhood",
        "AQI",
        "Green Cover (%)",
        "Healthcare Access",
        "Public Transit Score",
        "Congestion Index",
        "Latitude",
        "Longitude",
    ]
    return pd.DataFrame(neighborhoods, columns=columns)


def invert_minmax(series, lower, upper):
    return 10 * (upper - series) / (upper - lower)


def normalize_scores(raw_df):
    scores = raw_df[["Neighborhood", "Latitude", "Longitude"]].copy()
    scores["Air Quality Score"] = invert_minmax(raw_df["AQI"], 50, 130).clip(0, 10)
    scores["Green Cover Score"] = (raw_df["Green Cover (%)"] / 40 * 10).clip(0, 10)
    scores["Healthcare Score"] = raw_df["Healthcare Access"].clip(0, 10)
    scores["Transit Score"] = raw_df["Public Transit Score"].clip(0, 10)
    scores["Congestion Score"] = invert_minmax(raw_df["Congestion Index"], 35, 90).clip(0, 10)
    scores[SCORE_COLUMNS] = scores[SCORE_COLUMNS].round(2)
    return scores


def weighted_score(frame, weights):
    weight_series = pd.Series(weights, dtype=float)
    if weight_series.sum() == 0:
        return pd.Series([0] * len(frame), index=frame.index)
    return frame[weight_series.index].mul(weight_series, axis=1).sum(axis=1) / weight_series.sum()


def add_livability_outputs(scores_df, weights):
    df = scores_df.copy()
    df["Livability Score"] = weighted_score(df, weights).round(2)
    df["Rank"] = df["Livability Score"].rank(ascending=False, method="dense").astype(int)

    scaler = StandardScaler()
    scaled_scores = scaler.fit_transform(df[SCORE_COLUMNS])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
    df["Cluster"] = kmeans.fit_predict(scaled_scores)

    cluster_order = (
        df.groupby("Cluster")["Livability Score"]
        .mean()
        .sort_values(ascending=False)
        .index
        .tolist()
    )
    cluster_labels = {
        cluster_order[0]: "High",
        cluster_order[1]: "Medium",
        cluster_order[2]: "Low",
    }
    df["Livability Tier"] = df["Cluster"].map(cluster_labels)

    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(scaled_scores)
    df["PCA 1"] = components[:, 0]
    df["PCA 2"] = components[:, 1]

    return df.sort_values("Livability Score", ascending=False).reset_index(drop=True), pca


def top_strength(row):
    return row[SCORE_COLUMNS].idxmax().replace(" Score", "")


def score_badge(score):
    if score >= 7:
        return "High"
    if score >= 5:
        return "Medium"
    return "Low"


def make_map(df):
    city_map = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="CartoDB positron")
    cluster = MarkerCluster().add_to(city_map)

    for _, row in df.iterrows():
        popup_html = f"""
        <b>{row['Neighborhood']}</b><br>
        Score: {row['Livability Score']:.2f}/10<br>
        Tier: {row['Livability Tier']}<br>
        Top strength: {row['Top Strength']}
        """
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=9,
            color=TIER_COLORS[row["Livability Tier"]],
            fill=True,
            fill_color=TIER_COLORS[row["Livability Tier"]],
            fill_opacity=0.85,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{row['Neighborhood']}: {row['Livability Score']:.2f}",
        ).add_to(cluster)

    return city_map


with st.sidebar:
    st.title("Index weights")
    st.caption("Move the sliders to see rankings update live.")

    weights = {
        "Air Quality Score": st.slider("Air quality", 0.0, 3.0, 1.0, 0.1),
        "Green Cover Score": st.slider("Green cover", 0.0, 3.0, 1.0, 0.1),
        "Healthcare Score": st.slider("Healthcare", 0.0, 3.0, 1.0, 0.1),
        "Transit Score": st.slider("Public transit", 0.0, 3.0, 1.0, 0.1),
        "Congestion Score": st.slider("Congestion", 0.0, 3.0, 1.0, 0.1),
    }

    selected_neighborhoods = st.multiselect(
        "Compare neighborhoods",
        options=[
            "Jayanagar",
            "Indiranagar",
            "Koramangala",
            "Whitefield",
            "HSR Layout",
            "Electronic City",
            "BTM Layout",
            "Rajajinagar",
            "Yelahanka",
            "Hebbal",
        ],
        default=["Jayanagar", "Whitefield"],
    )

raw_df = load_data()
scores_df = normalize_scores(raw_df)
analysis_df, pca = add_livability_outputs(scores_df, weights)
analysis_df["Top Strength"] = analysis_df.apply(top_strength, axis=1)

top_area = analysis_df.iloc[0]
bottom_area = analysis_df.iloc[-1]
city_average = analysis_df["Livability Score"].mean()

st.title("Bengaluru Urban Livability Index")
st.write(
    "A civic dashboard for comparing neighborhood livability across air quality, green cover, "
    "healthcare access, public transit, and congestion."
)

metric_cols = st.columns(4)
metric_cols[0].metric("Top neighborhood", top_area["Neighborhood"], f"{top_area['Livability Score']:.2f}/10")
metric_cols[1].metric("Bottom neighborhood", bottom_area["Neighborhood"], f"{bottom_area['Livability Score']:.2f}/10")
metric_cols[2].metric("City average", f"{city_average:.2f}/10")
metric_cols[3].metric("Weakest dimension", analysis_df[SCORE_COLUMNS].mean().idxmin().replace(" Score", ""))

tab_rank, tab_explore, tab_clusters, tab_map, tab_data = st.tabs(
    ["Ranking", "Explore", "Clusters", "Map", "Data"]
)

with tab_rank:
    left, right = st.columns([1.1, 1])

    with left:
        st.subheader("Neighborhood leaderboard")
        table_df = analysis_df[
            ["Rank", "Neighborhood", "Livability Score", "Livability Tier"] + SCORE_COLUMNS
        ]
        st.dataframe(
            table_df.style.background_gradient(
                cmap=SCORE_CMAP,
                subset=["Livability Score"] + SCORE_COLUMNS,
                vmin=0,
                vmax=10,
            ),
            width="stretch",
            hide_index=True,
        )

    with right:
        st.subheader("Full ranking")
        fig = px.bar(
            analysis_df,
            x="Livability Score",
            y="Neighborhood",
            orientation="h",
            color="Livability Tier",
            color_discrete_map=TIER_COLORS,
            range_x=[0, 10],
            title="Composite livability score",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, legend_title_text="Tier")
        st.plotly_chart(fig, width="stretch")

with tab_explore:
    st.subheader("Normalized score heatmap")
    heatmap_df = analysis_df.set_index("Neighborhood")[SCORE_COLUMNS]
    fig = px.imshow(
        heatmap_df,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale=[PALETTE["poor"], PALETTE["moderate"], PALETTE["good"]],
        range_color=[0, 10],
        title="Dimension scores by neighborhood",
    )
    fig.update_layout(xaxis_title="Dimension", yaxis_title="Neighborhood")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Radar comparison")
    radar_names = selected_neighborhoods[:4]
    if not radar_names:
        st.info("Select at least one neighborhood from the sidebar.")
    else:
        radar_fig = px.line_polar(
            analysis_df[analysis_df["Neighborhood"].isin(radar_names)].melt(
                id_vars="Neighborhood",
                value_vars=SCORE_COLUMNS,
                var_name="Dimension",
                value_name="Score",
            ),
            r="Score",
            theta="Dimension",
            color="Neighborhood",
            line_close=True,
            range_r=[0, 10],
            title="Neighborhood profile comparison",
        )
        radar_fig.update_traces(fill="toself")
        st.plotly_chart(radar_fig, width="stretch")

    st.subheader("Raw indicator relationships")
    pair_source = raw_df.merge(
        analysis_df[["Neighborhood", "Livability Score", "Livability Tier"]],
        on="Neighborhood",
        how="left",
    )
    fig = px.scatter_matrix(
        pair_source,
        dimensions=[
            "AQI",
            "Green Cover (%)",
            "Healthcare Access",
            "Public Transit Score",
            "Congestion Index",
        ],
        color="Livability Tier",
        color_discrete_map=TIER_COLORS,
        title="Pairwise view of raw civic dimensions",
    )
    fig.update_traces(diagonal_visible=False)
    st.plotly_chart(fig, width="stretch")

with tab_clusters:
    left, right = st.columns([1.05, 1])

    with left:
        st.subheader("PCA view of K-Means clusters")
        fig = px.scatter(
            analysis_df,
            x="PCA 1",
            y="PCA 2",
            color="Livability Tier",
            text="Neighborhood",
            color_discrete_map=TIER_COLORS,
            title="K-Means clusters projected to two dimensions",
        )
        fig.update_traces(textposition="top center", marker={"size": 14, "line": {"width": 1, "color": "white"}})
        fig.update_layout(
            xaxis_title=f"PCA 1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)",
            yaxis_title=f"PCA 2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)",
            legend_title_text="Tier",
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Cluster summary")
        summary = (
            analysis_df.groupby("Livability Tier")[SCORE_COLUMNS + ["Livability Score"]]
            .mean()
            .reindex(["High", "Medium", "Low"])
            .round(2)
        )
        st.dataframe(summary, width="stretch")

with tab_map:
    st.subheader("Neighborhood map")
    components.html(make_map(analysis_df)._repr_html_(), height=580)

with tab_data:
    st.subheader("Raw synthetic data")
    st.dataframe(raw_df, width="stretch", hide_index=True)

    st.subheader("Normalized scoring data")
    st.dataframe(analysis_df, width="stretch", hide_index=True)

st.divider()

weakest_dimension = analysis_df[SCORE_COLUMNS].mean().idxmin().replace(" Score", "").lower()
low_tier = analysis_df[analysis_df["Livability Tier"] == "Low"]
low_names = ", ".join(low_tier["Neighborhood"].tolist()) if not low_tier.empty else "none"

st.markdown(
    f"""
    **Quick insight.** {top_area['Neighborhood']} currently leads the index, while
    {bottom_area['Neighborhood']} needs the most attention under the selected weights.
    The weakest city-wide dimension is **{weakest_dimension}**. Low-tier neighborhoods:
    **{low_names}**.
    """
)
