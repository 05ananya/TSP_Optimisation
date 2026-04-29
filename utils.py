import random
import pandas as pd
import folium
from folium.plugins import HeatMap
from typing import List, Tuple, Dict, Optional

PRIORITY_LEVELS = ["High", "Medium", "Low"]
PRIORITY_WEIGHTS = {"High": 3.0, "Medium": 2.0, "Low": 1.0}
PRIORITY_COLORS = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"}

# ---------------------------------------------------------
# Generate synthetic cities (0..100 range)
# ---------------------------------------------------------
def generate_cities(n: int) -> List[Tuple[float, float]]:
    """Generate random delivery stops, clustered for realism."""
    cities = []
    centers = [(20, 20), (50, 50), (80, 80), (30, 70), (70, 30)]
    for i in range(n):
        if i < len(centers) * 2:
            cx, cy = centers[i % len(centers)]
            x = cx + random.randint(-15, 15)
            y = cy + random.randint(-15, 15)
        else:
            x = random.randint(0, 100)
            y = random.randint(0, 100)
        cities.append((max(0, min(100, x)), max(0, min(100, y))))
    return cities


def generate_priorities(n: int) -> List[str]:
    """Generate delivery priorities with a realistic skew toward medium priority."""
    return random.choices(PRIORITY_LEVELS, weights=[0.25, 0.45, 0.30], k=n)


def build_stops_from_cities(cities: List[Tuple[float, float]], priorities: Optional[List[str]] = None) -> List[Dict]:
    """Combine coordinates and priorities into a single stop structure."""
    if priorities is None or len(priorities) != len(cities):
        priorities = generate_priorities(len(cities))

    stops = []
    for index, (lat, lon) in enumerate(cities):
        stops.append(
            {
                "id": index,
                "lat": lat,
                "lon": lon,
                "priority": priorities[index],
            }
        )
    return stops


def stops_to_coordinates(stops: List[Dict]) -> List[Tuple[float, float]]:
    """Extract only coordinates for routing algorithms."""
    return [(stop["lat"], stop["lon"]) for stop in stops]


def stops_dataframe(stops: List[Dict]) -> pd.DataFrame:
    """Create a tabular stop view for the UI."""
    return pd.DataFrame(
        [
            {
                "Latitude": stop["lat"],
                "Longitude": stop["lon"],
                "Priority": stop["priority"],
            }
            for stop in stops
        ]
    )


def priority_route_metrics(stops: List[Dict], route: List[int]) -> Dict[str, float]:
    """Compute route quality metrics that reward earlier service for urgent stops."""
    visit_order = route[:-1] if route and route[0] == route[-1] else route[:]
    delivered = [idx for idx in visit_order if 0 <= idx < len(stops)]
    if not delivered:
        return {
            "priority_score": 0.0,
            "avg_high_priority_rank": 0.0,
            "weighted_position_penalty": 0.0,
            "high_priority_coverage": 0.0,
        }

    weighted_score = 0.0
    total_weight = 0.0
    weighted_penalty = 0.0
    high_priority_ranks = []
    high_priority_total = 0
    n = len(delivered)

    for rank, stop_idx in enumerate(delivered, start=1):
        stop = stops[stop_idx]
        weight = PRIORITY_WEIGHTS.get(stop["priority"], 1.0)
        total_weight += weight
        weighted_score += weight * ((n - rank + 1) / n)
        weighted_penalty += weight * rank
        if stop["priority"] == "High":
            high_priority_total += 1
            high_priority_ranks.append(rank)

    priority_score = (weighted_score / total_weight) * 100 if total_weight else 0.0
    avg_high_priority_rank = sum(high_priority_ranks) / len(high_priority_ranks) if high_priority_ranks else 0.0
    high_priority_coverage = (len(high_priority_ranks) / high_priority_total * 100) if high_priority_total else 100.0

    return {
        "priority_score": priority_score,
        "avg_high_priority_rank": avg_high_priority_rank,
        "weighted_position_penalty": weighted_penalty,
        "high_priority_coverage": high_priority_coverage,
    }

# ---------------------------------------------------------
# Add heatmap layer to folium map
# ---------------------------------------------------------
def add_heatmap(m: folium.Map, cities: List[Tuple[float, float]]) -> None:
    heat_data = [[lat, lon] for lat, lon in cities]
    HeatMap(heat_data, radius=15, blur=10).add_to(m)

# ---------------------------------------------------------
# Compute route statistics
# ---------------------------------------------------------
def route_stats(cities: List[Tuple[float, float]], route: List[int]) -> dict:
    from tsp_algorithms import cached_distance
    distances = []
    for i in range(len(route) - 1):
        d = cached_distance(cities[route[i]], cities[route[i+1]])
        distances.append(d)
    return {
        "total": sum(distances),
        "segments": distances,
        "max": max(distances) if distances else 0,
        "min": min(distances) if distances else 0,
        "avg": sum(distances) / len(distances) if distances else 0
    }
