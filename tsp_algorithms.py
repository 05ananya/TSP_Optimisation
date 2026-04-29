import math
import time
import functools
from itertools import combinations
from typing import List, Tuple, Dict

# ---------------------------------------------------------
# Haversine distance (real world, in km)
# ---------------------------------------------------------
def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return distance in km between two points on Earth."""
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(a))

# ---------------------------------------------------------
# Cached distance (use Haversine for lat/lon, else Euclidean)
# ---------------------------------------------------------
@functools.lru_cache(maxsize=None)
def cached_distance(city1: Tuple[float, float], city2: Tuple[float, float]) -> float:
    """
    If coordinates look like lat/lon (approx -90..90, -180..180) use Haversine,
    otherwise fall back to Euclidean (for random generated cities).
    """
    lat1, lon1 = city1
    lat2, lon2 = city2
    # Simple heuristic: if both lat/lon are within plausible ranges, use Haversine
    if (-90 <= lat1 <= 90 and -180 <= lon1 <= 180 and
        -90 <= lat2 <= 90 and -180 <= lon2 <= 180):
        return haversine(lat1, lon1, lat2, lon2)
    else:
        # Euclidean distance for generated synthetic cities (0..100 range)
        return math.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)

# ---------------------------------------------------------
# Dynamic Programming TSP (Exact) – only for n <= 12
# ---------------------------------------------------------
def tsp_dp(cities: List[Tuple[float, float]]) -> Tuple[List[int], float, float]:
    """
    Exact TSP using DP (Held‑Karp). 
    Falls back to greedy + 2‑opt if n > 12.
    """
    n = len(cities)
    if n > 12:
        # fallback to improved greedy
        return tsp_greedy_2opt(cities)
    
    start_time = time.time()
    dist = [[cached_distance(cities[i], cities[j]) for j in range(n)] for i in range(n)]
    
    dp: Dict[Tuple[int, int], float] = {}
    parent: Dict[Tuple[int, int], int] = {}
    
    # base case
    for i in range(1, n):
        dp[(1 << i, i)] = dist[0][i]
    
    # fill DP
    for size in range(2, n):
        for subset in combinations(range(1, n), size):
            mask = 0
            for bit in subset:
                mask |= 1 << bit
            for j in subset:
                prev_mask = mask & ~(1 << j)
                best = float('inf')
                best_k = -1
                for k in subset:
                    if k == j:
                        continue
                    cost = dp[(prev_mask, k)] + dist[k][j]
                    if cost < best:
                        best = cost
                        best_k = k
                dp[(mask, j)] = best
                parent[(mask, j)] = best_k
    
    # final step
    full_mask = (1 << n) - 2
    min_cost = float('inf')
    last = -1
    for j in range(1, n):
        cost = dp[(full_mask, j)] + dist[j][0]
        if cost < min_cost:
            min_cost = cost
            last = j
    
    # reconstruct path
    route = [0]
    mask = full_mask
    j = last
    for _ in range(n - 1):
        route.append(j)
        temp = parent.get((mask, j), 0)
        mask &= ~(1 << j)
        j = temp
    route.append(0)
    route.reverse()
    
    return route, min_cost, time.time() - start_time

# ---------------------------------------------------------
# 2‑opt local optimization
# ---------------------------------------------------------
def two_opt(route: List[int], cities: List[Tuple[float, float]]) -> List[int]:
    """Improve a route by reversing segments that reduce total distance."""
    improved = True
    n = len(route)
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                # current distance (i-1,i) + (j,j+1)
                a, b = route[i-1], route[i]
                c, d = route[j], route[j+1]
                old = (cached_distance(cities[a], cities[b]) +
                       cached_distance(cities[c], cities[d]))
                # new distance after swap
                new = (cached_distance(cities[a], cities[c]) +
                       cached_distance(cities[b], cities[d]))
                if new < old:
                    route[i:j+1] = reversed(route[i:j+1])
                    improved = True
    return route

# ---------------------------------------------------------
# Greedy Nearest Neighbor + 2‑opt
# ---------------------------------------------------------
def tsp_greedy_2opt(cities: List[Tuple[float, float]]) -> Tuple[List[int], float, float]:
    start_time = time.time()
    n = len(cities)
    visited = [False] * n
    route = [0]
    visited[0] = True
    total = 0.0
    
    for _ in range(n - 1):
        last = route[-1]
        nearest = None
        best_dist = float('inf')
        for i in range(n):
            if not visited[i]:
                d = cached_distance(cities[last], cities[i])
                if d < best_dist:
                    best_dist = d
                    nearest = i
        route.append(nearest)
        visited[nearest] = True
        total += best_dist
    # return to start
    total += cached_distance(cities[route[-1]], cities[0])
    route.append(0)
    
    # apply 2‑opt improvement
    route = two_opt(route, cities)
    # recalc total distance
    total = 0.0
    for i in range(len(route) - 1):
        total += cached_distance(cities[route[i]], cities[route[i+1]])
    
    return route, total, time.time() - start_time

# ---------------------------------------------------------
# Legacy greedy (kept for compatibility)
# ---------------------------------------------------------
def tsp_greedy(cities: List[Tuple[float, float]]) -> Tuple[List[int], float, float]:
    start_time = time.time()
    n = len(cities)
    visited = [False] * n
    route = [0]
    visited[0] = True
    total = 0.0
    
    for _ in range(n - 1):
        last = route[-1]
        nearest = None
        best_dist = float('inf')
        for i in range(n):
            if not visited[i]:
                d = cached_distance(cities[last], cities[i])
                if d < best_dist:
                    best_dist = d
                    nearest = i
        route.append(nearest)
        visited[nearest] = True
        total += best_dist
    total += cached_distance(cities[route[-1]], cities[0])
    route.append(0)
    return route, total, time.time() - start_time