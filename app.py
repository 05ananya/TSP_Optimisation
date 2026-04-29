import streamlit as st
import pandas as pd
import folium
from folium.plugins import PolyLineTextPath
import streamlit.components.v1 as components
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import math
from datetime import datetime

from tsp_algorithms import tsp_dp, tsp_greedy   # only these two
from utils import (
    PRIORITY_COLORS,
    build_stops_from_cities,
    generate_cities,
    generate_priorities,
    priority_route_metrics,
    stops_dataframe,
    stops_to_coordinates,
)

# ---------------------------------------------------------
# Local distance function (to avoid import errors)
# ---------------------------------------------------------
def calculate_distance(city1, city2):
    """Euclidean distance between two (lat, lon) points."""
    return math.sqrt((city1[0] - city2[0])**2 + (city1[1] - city2[1])**2)


def priority_badge(priority):
    """Render a small colored badge for priority labels."""
    color = PRIORITY_COLORS.get(priority, "#64748b")
    return (
        f"<span style='background:{color}; color:white; border-radius:999px; "
        f"padding:0.2rem 0.55rem; font-size:0.8rem; font-weight:700;'>{priority}</span>"
    )


def apply_plotly_theme(fig, height=None):
    """Apply a high-contrast Plotly theme for light backgrounds."""
    axis_style = dict(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.25)",
        zeroline=False,
        linecolor="#94a3b8",
        tickfont=dict(color="#334155"),
        title_font=dict(color="#0f172a")
    )
    layout_updates = dict(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#0f172a"),
        title_font=dict(color="#0f172a", size=22),
        legend=dict(font=dict(color="#334155")),
        margin=dict(l=40, r=40, t=70, b=40)
    )
    if height is not None:
        layout_updates["height"] = height

    fig.update_layout(**layout_updates)
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def build_route_map(stops, route):
    """Create a map that shows route order and stop coordinates."""
    route_points = [(stops[idx]["lat"], stops[idx]["lon"]) for idx in route]
    center_lat = sum(lat for lat, _ in route_points) / len(route_points)
    center_lon = sum(lon for _, lon in route_points) / len(route_points)

    route_map = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles="cartodbpositron")

    for segment_index in range(len(route) - 1):
        start_idx = route[segment_index]
        end_idx = route[segment_index + 1]
        start_point = cities[start_idx]
        end_point = cities[end_idx]
        folium.PolyLine(
            [start_point, end_point],
            color="#2563eb",
            weight=5,
            opacity=0.85,
            tooltip=f"Step {segment_index + 1}: Stop {start_idx} -> Stop {end_idx}",
        ).add_to(route_map)

    for sequence, stop_idx in enumerate(route, start=1):
        stop = stops[stop_idx]
        lat, lon = stop["lat"], stop["lon"]
        popup_text = (
            f"Sequence {sequence}<br>"
            f"Stop {stop_idx}<br>"
            f"Priority: {stop['priority']}<br>"
            f"Latitude: {lat:.4f}<br>"
            f"Longitude: {lon:.4f}"
        )
        folium.Marker(
            [lat, lon],
            tooltip=f"Step {sequence}: Stop {stop_idx}",
            popup=folium.Popup(popup_text, max_width=220),
            icon=folium.DivIcon(
                html=f"""
                <div style="
                    background:#2563eb;
                    color:white;
                    border:2px solid white;
                    border-radius:999px;
                    width:28px;
                    height:28px;
                    line-height:24px;
                    text-align:center;
                    font-weight:700;
                    box-shadow:0 2px 8px rgba(15,23,42,0.25);
                ">{sequence}</div>
                """
            )
        ).add_to(route_map)

    route_map.fit_bounds(route_points, padding=(30, 30))
    return route_map


def build_step_route_map(stops, route):
    """Create a second dashboard map with path labels drawn segment by segment."""
    route_points = [(stops[idx]["lat"], stops[idx]["lon"]) for idx in route]
    center_lat = sum(lat for lat, _ in route_points) / len(route_points)
    center_lon = sum(lon for _, lon in route_points) / len(route_points)

    step_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=5,
        tiles="cartodbpositron",
        width=625,
        height=560,
        control_scale=True,
    )

    for stop_idx, stop in enumerate(stops):
        lat, lon = stop["lat"], stop["lon"]
        marker_color = "red" if stop["priority"] == "High" else "orange" if stop["priority"] == "Medium" else "green"
        folium.Marker(
            [lat, lon],
            tooltip=f"Stop {stop_idx} • {stop['priority']}",
            popup=f"Stop {stop_idx}<br>Priority: {stop['priority']}<br>Latitude: {lat:.4f}<br>Longitude: {lon:.4f}",
            icon=folium.Icon(color=marker_color, icon="info-sign"),
        ).add_to(step_map)
        folium.CircleMarker(
            [lat, lon],
            radius=8,
            color=PRIORITY_COLORS.get(stop["priority"], "#667eea"),
            fill=True,
            fill_color=PRIORITY_COLORS.get(stop["priority"], "#667eea"),
            fill_opacity=0.9,
        ).add_to(step_map)

    for path_number in range(len(route) - 1):
        start_idx = route[path_number]
        end_idx = route[path_number + 1]
        start_point = (stops[start_idx]["lat"], stops[start_idx]["lon"])
        end_point = (stops[end_idx]["lat"], stops[end_idx]["lon"])
        line = folium.PolyLine(
            [start_point, end_point],
            color="#2563eb",
            weight=4,
            opacity=0.9,
            tooltip=f"Path {path_number + 1}: Stop {start_idx} -> Stop {end_idx}",
        )
        line.add_to(step_map)

        PolyLineTextPath(
            line,
            "      ➜      ",
            repeat=True,
            offset=8,
            attributes={"fill": "#1d4ed8", "font-size": "16", "font-weight": "bold"},
        ).add_to(step_map)

        mid_lat = (start_point[0] + end_point[0]) / 2
        mid_lon = (start_point[1] + end_point[1]) / 2
        folium.Marker(
            [mid_lat, mid_lon],
            icon=folium.DivIcon(
                html=f"""
                <div style="
                    background:rgba(255,255,255,0.9);
                    border:1px solid #93c5fd;
                    border-radius:8px;
                    color:#1d4ed8;
                    font-size:12px;
                    font-weight:700;
                    padding:2px 6px;
                    white-space:nowrap;
                    box-shadow:0 1px 6px rgba(15,23,42,0.15);
                ">Path {path_number + 1}</div>
                """
            ),
        ).add_to(step_map)

    step_map.fit_bounds(route_points, padding=(30, 30))
    return step_map

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Porter-Style Route Optimizer | Delivery Partner",
    layout="wide",
    page_icon="🚚"
)

# ---------------------------------------------------------
# SESSION STATE (add history)
# ---------------------------------------------------------
if "stops" not in st.session_state:
    st.session_state.stops = []
if "results" not in st.session_state:
    st.session_state.results = None
if "clicked_point" not in st.session_state:
    st.session_state.clicked_point = None
if "history" not in st.session_state:
    st.session_state.history = []   # each: {"date": str, "stops": int, "distance": float}

# ---------------------------------------------------------
# CUSTOM CSS – FIXED CONTRAST
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Main container background */
    .main {
        background-color: #f8f9fa;
    }
    /* Sidebar: dark background, light text */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #f1f5f9 !important;
    }
    /* Sidebar buttons */
    section[data-testid="stSidebar"] .stButton button {
        background: #3b82f6;
        color: white !important;
        border: none;
    }
    /* Main area text: dark */
    .main * {
        color: #1e293b !important;
    }
    /* Headers in main area */
    .main h1, .main h2, .main h3, .main h4 {
        color: #0f172a !important;
    }
    /* Metric cards (gradient) – ensure white text */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card h2, .metric-card h3, .metric-card p {
        color: white !important;
    }
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: white;
        padding: 0.5rem;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        color: #475569 !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
    }
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    /* Inputs: keep form fields white with readable text */
    .stNumberInput input {
        background-color: white !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
    }
    .stNumberInput [data-baseweb="input"] {
        background-color: white !important;
        border-radius: 10px;
    }
    .stNumberInput button {
        background-color: white !important;
        color: #0f172a !important;
    }
    .stNumberInput label {
        color: #0f172a !important;
    }
    /* Select boxes: keep dropdowns white with readable text */
    .stSelectbox label {
        color: #0f172a !important;
    }
    .stSelectbox [data-baseweb="select"] > div {
        background-color: white !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
    }
    .stSelectbox [data-baseweb="select"] span,
    .stSelectbox [data-baseweb="select"] div {
        color: #0f172a !important;
    }
    /* Info/warning boxes */
    .stAlert {
        background-color: #e2e8f0;
    }
    .stAlert .stMarkdown {
        color: #0f172a !important;
    }
    /* Dataframe */
    .stDataFrame {
        background-color: white;
    }
    /* Metric cards from st.metric */
    div[data-testid="stMetric"] {
        background-color: white;
        border-radius: 12px;
        padding: 0.8rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
    div[data-testid="stMetric"] p {
        color: #475569 !important;
    }
    div[data-testid="stMetric"] .stMetricValue,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: #0f172a !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #64748b !important;
    }
    /* Sidebar quick stats: dark text on white metric cards */
    section[data-testid="stSidebar"] div[data-testid="stMetric"] label,
    section[data-testid="stSidebar"] div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    section[data-testid="stSidebar"] div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
    section[data-testid="stSidebar"] div[data-testid="stMetric"] p,
    section[data-testid="stSidebar"] div[data-testid="stMetric"] [data-testid="stMetricValue"],
    section[data-testid="stSidebar"] div[data-testid="stMetric"] [data-testid="stMetricValue"] *,
    section[data-testid="stSidebar"] div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0;
    }
    /* Success/info blocks */
    .stSuccess, .stInfo, .stWarning {
        background-color: #f1f5f9;
    }
    /* Dashboard map section */
    .map-section {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1rem 1rem 0.5rem 1rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    }
    .map-section h3 {
        margin-top: 0;
        margin-bottom: 0.35rem;
    }
    .map-section p {
        margin-bottom: 0.75rem;
        color: #475569 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR (Driver Panel)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🚚 Driver Control Panel")
    st.markdown("---")
    
    st.markdown("### 📊 Route Configuration")
    n = st.slider("Number of Delivery Stops", 3, 15, 5, 
                  help="Select how many delivery locations to generate")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🎲 Generate Stops", use_container_width=True):
            generated_cities = generate_cities(n)
            st.session_state.stops = build_stops_from_cities(generated_cities, generate_priorities(n))
            st.session_state.results = None
    
    with col2:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.stops = []
            st.session_state.results = None
    st.markdown("---")
    st.markdown("### 📈 Quick Stats")
    
    if st.session_state.stops:
        st.metric("Total Stops", len(st.session_state.stops))
        n_stops = len(st.session_state.stops)
        if n_stops <= 8:
            complexity = "Low"
            color = "🟢"
        elif n_stops <= 12:
            complexity = "Medium"
            color = "🟡"
        else:
            complexity = "High"
            color = "🔴"
        st.markdown(f"**Route Complexity:** {color} {complexity}")
        st.caption(f"{n_stops} stops • {2**n_stops * n_stops**2:,} possible routes")
        priority_counts = pd.Series([stop["priority"] for stop in st.session_state.stops]).value_counts()
        st.caption(
            "Priority Mix: "
            + ", ".join(f"{level} {priority_counts.get(level, 0)}" for level in ["High", "Medium", "Low"])
        )
    
    st.markdown("---")
    st.markdown("### 📜 Saved Routes")
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, height=150)
    else:
        st.caption("No saved routes yet.")

# ---------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; color:white;">🚚 Delivery Partner Route Optimizer</h1>
    <p style="margin:0.5rem 0 0 0; opacity:0.9;">Smart TSP Optimization for Delivery Professionals</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📍 Add Delivery Stops",
    "✨ Optimize Route", 
    "📊 Delivery Dashboard"
])

# =========================================================
# TAB 1 — ADD STOPS (unchanged)
# =========================================================
with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### ✍️ Manual Entry")
        lat = st.number_input("Latitude", value=12.9716, format="%.4f")
        lon = st.number_input("Longitude", value=77.5946, format="%.4f")
        priority = st.selectbox("Delivery Priority", ["High", "Medium", "Low"], index=1)
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("➕ Add Stop", use_container_width=True):
                st.session_state.stops.append({"id": len(st.session_state.stops), "lat": lat, "lon": lon, "priority": priority})
        with col_b:
            if st.button("↩️ Remove Last", use_container_width=True):
                if st.session_state.stops:
                    st.session_state.stops.pop()
        st.markdown("---")
        st.markdown("### 📍 Current Stops")
        if st.session_state.stops:
            df_stops = stops_dataframe(st.session_state.stops)
            df_stops.index = range(1, len(df_stops) + 1)
            st.dataframe(df_stops, use_container_width=True, height=300)
        else:
            st.info("No stops added yet. Add stops manually or use the map below.")
    with col2:
        st.markdown("### 🗺️ Interactive Map")
        st.caption("Click anywhere on the map to add a delivery stop")
        center = [20.5937, 78.9629]
        m = folium.Map(location=center, zoom_start=5, tiles="cartodbpositron")
        for i, stop in enumerate(st.session_state.stops):
            lat, lon = stop["lat"], stop["lon"]
            marker_color = "red" if stop["priority"] == "High" else "orange" if stop["priority"] == "Medium" else "green"
            folium.Marker([lat, lon], tooltip=f"Stop {i+1} • {stop['priority']}",
                          icon=folium.Icon(color=marker_color, icon="info-sign")).add_to(m)
            folium.CircleMarker([lat, lon], radius=8, color=PRIORITY_COLORS[stop["priority"]], fill=True).add_to(m)
        map_data = st_folium(m, width=700, height=500)
        if map_data and map_data["last_clicked"]:
            lat = map_data["last_clicked"]["lat"]
            lon = map_data["last_clicked"]["lng"]
            st.session_state.clicked_point = (lat, lon)
    if st.session_state.clicked_point:
        st.markdown("---")
        col_confirm, _ = st.columns([1, 2])
        with col_confirm:
            st.info(f"📍 Selected: ({st.session_state.clicked_point[0]:.4f}, {st.session_state.clicked_point[1]:.4f})")
            if st.button("✅ Confirm Add Stop"):
                st.session_state.stops.append({
                    "id": len(st.session_state.stops),
                    "lat": st.session_state.clicked_point[0],
                    "lon": st.session_state.clicked_point[1],
                    "priority": priority,
                })
                st.session_state.clicked_point = None
                st.rerun()

# =========================================================
# TAB 2 — OPTIMIZATION (unchanged)
# =========================================================
with tab2:
    st.markdown("### 🎯 Route Optimization")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Compute Best Route", use_container_width=True, type="primary"):
            if len(st.session_state.stops) < 3:
                st.warning("⚠️ Please add at least 3 delivery stops before optimizing")
            else:
                with st.spinner("Calculating optimal route..."):
                    coordinates = stops_to_coordinates(st.session_state.stops)
                    dp_route, dp_dist, dp_time = tsp_dp(coordinates)
                    gr_route, gr_dist, gr_time = tsp_greedy(coordinates)
                    st.session_state.results = {
                        "dp_route": dp_route,
                        "dp_dist": dp_dist,
                        "dp_time": dp_time,
                        "gr_route": gr_route,
                        "gr_dist": gr_dist,
                        "gr_time": gr_time,
                        "dp_priority": priority_route_metrics(st.session_state.stops, dp_route),
                        "gr_priority": priority_route_metrics(st.session_state.stops, gr_route)
                    }
                    st.success("✅ Route optimization complete!")
    
    if st.session_state.results:
        r = st.session_state.results
        st.markdown("---")
        st.markdown("### 📊 Performance Metrics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 Optimal Route</h3>
                <h2>{round(r['dp_dist'], 2)}</h2>
                <p>distance units</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>⚡ Greedy Route</h3>
                <h2>{round(r['gr_dist'], 2)}</h2>
                <p>distance units</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            saved = r['gr_dist'] - r['dp_dist']
            saved_percent = (saved / r['gr_dist']) * 100 if r['gr_dist'] > 0 else 0
            st.markdown(f"""
            <div class="metric-card">
                <h3>💚 Distance Saved</h3>
                <h2>{round(saved, 2)}</h2>
                <p>({saved_percent:.1f}% improvement)</p>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>⏱️ Computation Time</h3>
                <h2>{r['dp_time']:.3f}s</h2>
                <p>optimal algorithm</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 📈 Algorithm Comparison")
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            fig_dist = go.Figure(data=[
                go.Bar(name='Optimal (DP)', x=['Route Distance'], y=[r['dp_dist']], marker_color='#4CAF50'),
                go.Bar(name='Greedy', x=['Route Distance'], y=[r['gr_dist']], marker_color='#FF9800')
            ])
            fig_dist.update_layout(title="Route Distance Comparison", yaxis_title="Distance (units)",
                                   xaxis_title="Algorithm")
            apply_plotly_theme(fig_dist)
            st.plotly_chart(fig_dist, use_container_width=True)
        with col_chart2:
            fig_time = go.Figure(data=[
                go.Bar(name='Optimal (DP)', x=['Computation Time'], y=[r['dp_time']], marker_color='#4CAF50'),
                go.Bar(name='Greedy', x=['Computation Time'], y=[r['gr_time']], marker_color='#FF9800')
            ])
            fig_time.update_layout(title="Computation Time Comparison", yaxis_title="Time (seconds)",
                                   xaxis_title="Algorithm")
            apply_plotly_theme(fig_time)
            st.plotly_chart(fig_time, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🗺️ Route Details")
        col_route1, col_route2 = st.columns(2)
        with col_route1:
            st.markdown("#### ✅ Optimal Route (Recommended)")
            route_list = " → ".join([f"Stop {i}" for i in r['dp_route']])
            st.success(f"**Route Order:** {route_list}")
            st.markdown("**Segment Breakdown:**")
            for idx in range(len(r['dp_route']) - 1):
                st.caption(f"Stop {r['dp_route'][idx]} → Stop {r['dp_route'][idx+1]}")
        with col_route2:
            st.markdown("#### ⚡ Greedy Route (Alternative)")
            route_list_gr = " → ".join([f"Stop {i}" for i in r['gr_route']])
            st.info(f"**Route Order:** {route_list_gr}")

# =========================================================
# TAB 3 — DELIVERY DASHBOARD (with Save Route & ETA)
# =========================================================
with tab3:
    st.markdown("### 📊 Delivery Analytics Dashboard")
    
    if st.session_state.results and st.session_state.stops:
        r = st.session_state.results
        stops = st.session_state.stops
        cities = stops_to_coordinates(stops)
        efficiency = r['dp_priority']['priority_score'] - r['gr_priority']['priority_score']
        
        # Summary Cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Delivery Stops", len(cities), delta="stops to visit", delta_color="off")
        with col2:
            st.metric(
                "Priority Score",
                f"{r['dp_priority']['priority_score']:.1f}",
                delta=f"{r['dp_priority']['priority_score'] - r['gr_priority']['priority_score']:+.1f} vs greedy",
                delta_color="normal"
            )
        with col3:
            st.metric("Optimal Distance", f"{round(r['dp_dist'], 2)} units", delta="total travel", delta_color="off")
        with col4:
            avg_high_rank = r['dp_priority']['avg_high_priority_rank']
            rank_label = f"{avg_high_rank:.1f}" if avg_high_rank else "N/A"
            st.metric("Avg. Urgent Stop Rank", rank_label, delta="lower is better", delta_color="off")
        
        # --- SAVE ROUTE BUTTON ---
        st.markdown("---")
        col_save, col_eta = st.columns(2)
        with col_save:
            if st.button("💾 Save Current Route", use_container_width=True):
                st.session_state.history.append({
                    "date": datetime.now().strftime("%H:%M:%S"),
                    "stops": len(cities),
                    "distance": round(r['dp_dist'], 2)
                })
                st.success("Route saved to sidebar history!")
                st.rerun()
        
        # --- ETA ESTIMATION ---
        with col_eta:
            st.markdown("### 🕒 Estimated Time of Arrival")
            avg_speed = st.number_input("Average speed (km/h)", min_value=10, max_value=100, value=40, step=5)
            distance_km = r['dp_dist']   # treat distance units as km
            eta_hours = distance_km / avg_speed
            eta_minutes = eta_hours * 60
            st.info(f"⏱️ At {avg_speed} km/h, estimated driving time: **{eta_minutes:.0f} minutes** ({eta_hours:.1f} hours)")
        
        st.markdown("---")
        st.markdown("""
        <div class="map-section">
            <h3>Step-by-Step Delivery Map</h3>
            <p>Each route segment is marked directly on the map as Path 1, Path 2, and so on.</p>
        </div>
        """, unsafe_allow_html=True)

        step_route_map = build_step_route_map(stops, r['dp_route'])
        components.html(step_route_map._repr_html_(), height=590, scrolling=False)

        # Advanced Analytics Charts
        st.markdown("---")
        st.markdown("### 📈 Advanced Analytics")
        
        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=('Distance Distribution', 'Route Efficiency Analysis',
                                          'Stop-wise Distance', 'Cumulative Distance'),
                            specs=[[{'type': 'pie'}, {'type': 'bar'}],
                                   [{'type': 'scatter'}, {'type': 'scatter'}]])
        
        segment_distances = []
        for i in range(len(r['dp_route']) - 1):
            from_city = cities[r['dp_route'][i]]
            to_city = cities[r['dp_route'][i+1]]
            dist = calculate_distance(from_city, to_city)   # using local function
            segment_distances.append(dist)
        
        fig.add_trace(go.Pie(labels=[f"Segment {i+1}" for i in range(len(segment_distances))],
                             values=segment_distances, hole=0.3), row=1, col=1)
        fig.add_trace(go.Bar(x=['DP Optimal', 'Greedy'], y=[r['dp_dist'], r['gr_dist']],
                             marker_color=['#4CAF50', '#FF9800'],
                             text=[f"{r['dp_dist']:.1f}", f"{r['gr_dist']:.1f}"], textposition='auto'), row=1, col=2)
        fig.add_trace(go.Scatter(x=list(range(1, len(segment_distances)+1)), y=segment_distances,
                                 mode='lines+markers', name='Segment Distance',
                                 line=dict(color='#667eea', width=2), marker=dict(size=8, color='#764ba2')), row=2, col=1)
        cumulative = np.cumsum(segment_distances)
        fig.add_trace(go.Scatter(x=list(range(1, len(cumulative)+1)), y=cumulative,
                                 mode='lines+markers', name='Cumulative Distance',
                                 fill='tozeroy', line=dict(color='#4CAF50', width=2)), row=2, col=2)
        
        fig.update_layout(showlegend=True, title_text="Route Analytics Dashboard")
        fig.update_xaxes(title_text="Segment Number", row=2, col=1)
        fig.update_yaxes(title_text="Distance", row=2, col=1)
        fig.update_xaxes(title_text="Number of Segments", row=2, col=2)
        fig.update_yaxes(title_text="Cumulative Distance", row=2, col=2)
        apply_plotly_theme(fig, height=800)
        st.plotly_chart(fig, use_container_width=True)
        
        # Driver Instructions
        st.markdown("---")
        st.markdown("### 🚚 Driver Turn-by-Turn Instructions")
        for idx in range(len(r['dp_route']) - 1):
            from_stop = r['dp_route'][idx]
            to_stop = r['dp_route'][idx+1]
            from_city = cities[from_stop]
            to_city = cities[to_stop]
            segment_dist = calculate_distance(from_city, to_city)
            with st.container():
                col_num, col_inst, col_dist = st.columns([1, 3, 1])
                with col_num:
                    st.markdown(f"#### 🛑 Stop {idx+1}")
                with col_inst:
                    st.markdown(f"**Go from Stop {from_stop} → Stop {to_stop}**")
                with col_dist:
                    st.markdown(f"*Distance: {segment_dist:.2f} units*")
                if idx < len(r['dp_route']) - 2:
                    st.markdown("↓")
        
        # Performance Summary
        st.markdown("---")
        st.markdown("### 📊 Performance Summary Report")
        col_sum1, col_sum2, col_sum3 = st.columns(3)
        with col_sum1:
            st.markdown("**✅ Strengths**")
            st.success(f"• {efficiency:.1f}% better than greedy")
            st.success(f"• {len(cities)} stops optimized")
        with col_sum2:
            st.markdown("**⚠️ Considerations**")
            if len(cities) > 10:
                st.warning("• High number of stops")
            st.warning(f"• Total travel: {r['dp_dist']:.2f} units")
        with col_sum3:
            st.markdown("**🎯 Recommendations**")
            st.info("• Follow optimal route order")
            st.info("• Update stops in real-time")
        
    else:
        st.info("🚀 Please compute a route first in the 'Optimize Route' tab to see the dashboard")
        st.image("https://cdn-icons-png.flaticon.com/512/3418/3418886.png", width=200)
