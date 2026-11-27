"""Unified Geodesic TSP active visual coverage scheduler (FUEL/TARE-inspired)."""
import math
import time

import numpy as np
from osp_tb4.core import safe_grid, world_to_cell
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

EXACT_TSP_LIMIT = 10


def _wrap_angle(angle: float) -> float:
    return math.remainder(angle, 2.0 * math.pi)


def _crop_bounds(reachable: np.ndarray):
    rows, cols = np.nonzero(reachable)
    if not len(rows):
        return None
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    return r0, r1, c0, c1


def _build_csr_from_ids(reachable: np.ndarray, node_id: np.ndarray, num_nodes: int, resolution: float):
    """Build 8-connected collision-free CSR graph over caller-provided cell IDs."""
    h, w = reachable.shape
    starts, ends, weights = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), min(h, h - dr)
        c0, c1 = max(0, -dc), min(w, w - dc)
        valid = reachable[r0:r1, c0:c1] & reachable[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        if dr and dc:
            valid = valid & reachable[r0 + dr:r1 + dr, c0:c1] & reachable[r0:r1, c0 + dc:c1 + dc]
        if not np.any(valid):
            continue
        a = node_id[r0:r1, c0:c1][valid]
        b = node_id[r0 + dr:r1 + dr, c0 + dc:c1 + dc][valid]
        starts.append(a)
        ends.append(b)
        weights.append(np.full(len(a), resolution * math.hypot(dr, dc), dtype=np.float64))
    if not starts:
        return csr_matrix((num_nodes, num_nodes), dtype=np.float64)
    return coo_matrix(
        (np.concatenate(weights), (np.concatenate(starts), np.concatenate(ends))),
        shape=(num_nodes, num_nodes),
    ).tocsr()


def build_safe_graph(reachable: np.ndarray, resolution: float):
    """Build 8-connected collision-free CSR graph without diagonal corner cutting."""
    h, w = reachable.shape
    n = h * w
    if not np.any(reachable):
        return csr_matrix((n, n), dtype=np.float64)
    ids = np.arange(n, dtype=np.int32).reshape(h, w)
    return _build_csr_from_ids(reachable, ids, n, resolution)


def _build_compact_graph(reachable: np.ndarray, resolution: float):
    """Build 8-connected collision-free CSR graph indexed cleanly over True cells only (0..M-1)."""
    h, w = reachable.shape
    node_id = np.full((h, w), -1, dtype=np.int32)
    m = int(np.count_nonzero(reachable))
    if m == 0:
        return csr_matrix((0, 0), dtype=np.float64), node_id
    node_id[reachable] = np.arange(m, dtype=np.int32)
    return _build_csr_from_ids(reachable, node_id, m, resolution), node_id


def _snap_to_cell(local_reachable: np.ndarray, local_cells: np.ndarray,
                  r_off: int, c_off: int, resolution: float, origin, xy, max_snap: float = 0.45):
    """Snap a world XY coordinate to a local cropped (row, col), or None if unreachable."""
    gr, gc = world_to_cell(xy, resolution, origin)
    lr, lc = gr - r_off, gc - c_off
    h, w = local_reachable.shape
    if 0 <= lr < h and 0 <= lc < w and local_reachable[lr, lc]:
        return int(lr), int(lc)
    if not len(local_cells):
        return None
    dists = np.linalg.norm(local_cells - np.array([lr, lc]), axis=1) * resolution
    best = int(np.argmin(dists))
    if float(dists[best]) > max_snap:
        return None
    cell_rc = local_cells[best]
    return int(cell_rc[0]), int(cell_rc[1])


def geodesic_matrix(reachable: np.ndarray, resolution: float, origin, start_xy, target_xys):
    """Compute exact start->target and target<->target geodesic distances via one batched Dijkstra."""
    bounds = _crop_bounds(reachable)
    if bounds is None or not target_xys:
        return [], np.empty(0, dtype=np.float64), np.empty((0, 0), dtype=np.float64)
    r0, r1, c0, c1 = bounds
    sub = np.ascontiguousarray(reachable[r0:r1, c0:c1])
    local_cells = np.argwhere(sub)
    start_rc = _snap_to_cell(sub, local_cells, r0, c0, resolution, origin, start_xy, max_snap=0.45)
    if start_rc is None:
        return [], np.empty(0, dtype=np.float64), np.empty((0, 0), dtype=np.float64)
    kept_indices = []
    target_rcs = []
    for idx, xy in enumerate(target_xys):
        trc = _snap_to_cell(sub, local_cells, r0, c0, resolution, origin, xy, max_snap=0.45)
        if trc is not None:
            kept_indices.append(idx)
            target_rcs.append(trc)
    if not kept_indices:
        return [], np.empty(0, dtype=np.float64), np.empty((0, 0), dtype=np.float64)
    if int(np.count_nonzero(sub)) > 30000 and resolution <= 0.06:
        h, w = sub.shape
        ph, pw = h % 2, w % 2
        sub_pad = np.pad(sub, ((0, ph), (0, pw)), constant_values=False) if (ph or pw) else sub
        sub_g = sub_pad.reshape((h + ph) // 2, 2, (w + pw) // 2, 2).any(axis=(1, 3))
        res_g = resolution * 2.0
        start_g = (start_rc[0] // 2, start_rc[1] // 2)
        target_gs = [(rc[0] // 2, rc[1] // 2) for rc in target_rcs]
    else:
        sub_g, res_g, start_g, target_gs = sub, resolution, start_rc, target_rcs
    graph, node_id = _build_compact_graph(sub_g, res_g)
    start_id = int(node_id[start_g[0], start_g[1]])
    target_ids = [int(node_id[rc[0], rc[1]]) for rc in target_gs]
    unique_ids = list(dict.fromkeys([start_id] + target_ids))
    row_of = {nid: pos for pos, nid in enumerate(unique_ids)}
    dist_mat = np.atleast_2d(dijkstra(graph, directed=False, indices=unique_ids))
    start_row = dist_mat[row_of[start_id]]
    finite_mask = [i for i, tid in enumerate(target_ids) if np.isfinite(start_row[tid])]
    if not finite_mask:
        return [], np.empty(0, dtype=np.float64), np.empty((0, 0), dtype=np.float64)
    final_indices = [kept_indices[i] for i in finite_mask]
    final_ids = [target_ids[i] for i in finite_mask]
    start_dists = start_row[final_ids].astype(np.float64, copy=True)
    row_idx = [row_of[tid] for tid in final_ids]
    pair_dists = dist_mat[np.ix_(row_idx, final_ids)].astype(np.float64, copy=True)
    np.fill_diagonal(pair_dists, 0.0)
    return final_indices, start_dists, pair_dists


def _tour_cost(order, start_costs: np.ndarray, pair_costs: np.ndarray) -> float:
    if not order:
        return 0.0
    cost = float(start_costs[order[0]])
    for a, b in zip(order, order[1:]):
        cost += float(pair_costs[a, b])
    return cost


def _held_karp_open_tsp(start_costs: np.ndarray, pair_costs: np.ndarray):
    k = len(start_costs)
    full = (1 << k) - 1
    inf = 1e18
    dp = [[inf] * k for _ in range(1 << k)]
    parent = [[-1] * k for _ in range(1 << k)]
    for i in range(k):
        dp[1 << i][i] = float(start_costs[i])
    for mask in range(1, 1 << k):
        row = dp[mask]
        for last in range(k):
            cur = row[last]
            if cur >= inf:
                continue
            p_last = pair_costs[last]
            rem = full ^ mask
            while rem:
                lsb = rem & -rem
                nxt = lsb.bit_length() - 1
                rem ^= lsb
                nmask = mask | lsb
                cand = cur + float(p_last[nxt])
                if cand < dp[nmask][nxt]:
                    dp[nmask][nxt] = cand
                    parent[nmask][nxt] = last
    best_last = min(range(k), key=lambda i: dp[full][i])
    best_cost = dp[full][best_last]
    order = []
    mask, last = full, best_last
    while last != -1:
        order.append(last)
        prev = parent[mask][last]
        mask ^= 1 << last
        last = prev
    order.reverse()
    return order, float(best_cost)


def _two_opt_open_tsp(start_costs: np.ndarray, pair_costs: np.ndarray):
    k = len(start_costs)
    best_order = list(range(k))
    best_cost = _tour_cost(best_order, start_costs, pair_costs)
    for seed in range(min(k, 8)):
        unvisited = set(range(k))
        order = [seed]
        unvisited.remove(seed)
        while unvisited:
            cur = order[-1]
            nxt = min(unvisited, key=lambda idx: pair_costs[cur, idx])
            order.append(nxt)
            unvisited.remove(nxt)
        cur_cost = _tour_cost(order, start_costs, pair_costs)
        improved = True
        while improved:
            improved = False
            for i in range(k - 1):
                for j in range(i + 1, k):
                    cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    cand_cost = _tour_cost(cand, start_costs, pair_costs)
                    if cand_cost + 1e-9 < cur_cost:
                        order = cand
                        cur_cost = cand_cost
                        improved = True
                        break
                if improved:
                    break
        if cur_cost < best_cost:
            best_cost = cur_cost
            best_order = order
    return best_order, float(best_cost)


def _myopic_nn_order(start_costs: np.ndarray, pair_costs: np.ndarray):
    """Compare against greedy 1-step baseline: start at input index 0, then nearest unvisited."""
    k = len(start_costs)
    if k == 0:
        return [], 0.0
    unvisited = set(range(k))
    order = [0]
    unvisited.remove(0)
    while unvisited:
        cur = order[-1]
        nxt = min(unvisited, key=lambda idx: (pair_costs[cur, idx], idx))
        order.append(nxt)
        unvisited.remove(nxt)
    return order, _tour_cost(order, start_costs, pair_costs)


def solve_open_tsp(start_costs: np.ndarray, pair_costs: np.ndarray):
    """Solve fixed-start, free-end open-loop TSP; return (order, tour_cost, myopic_cost)."""
    start_costs = np.asarray(start_costs, dtype=np.float64)
    pair_costs = np.asarray(pair_costs, dtype=np.float64)
    k = len(start_costs)
    if k == 0:
        return [], 0.0, 0.0
    if k == 1:
        c = float(start_costs[0])
        return [0], c, c
    clean_pairs = np.where(np.isfinite(pair_costs), pair_costs, 1e6)
    _, myopic_cost = _myopic_nn_order(start_costs, clean_pairs)
    if k <= EXACT_TSP_LIMIT:
        order, tour_cost = _held_karp_open_tsp(start_costs, clean_pairs)
    else:
        order, tour_cost = _two_opt_open_tsp(start_costs, clean_pairs)
    return order, float(tour_cost), float(myopic_cost)


def deduplicate_candidates(candidates, min_sep: float = 1.0, max_k: int = 10):
    """Retain spatially distinct viewpoints/frontiers while preserving kind diversity."""
    selected = []
    for cand in candidates:
        xy = np.asarray(cand["xy"], dtype=np.float64)[:2]
        if any(math.hypot(xy[0] - s["xy"][0], xy[1] - s["xy"][1]) < min_sep for s in selected):
            continue
        item = dict(cand)
        item["xy"] = np.asarray(xy, dtype=np.float64)
        selected.append(item)
        if len(selected) >= max_k:
            break
    return selected


def plan_tsp_order(
    grid: np.ndarray,
    resolution: float,
    origin,
    robot_xy,
    robot_yaw: float,
    candidates,
    v_max: float = 0.30,
    w_max: float = 0.50,
    yaw_weight: float = 0.6,
    clearance: float = 0.30,
    min_sep: float = 1.0,
    max_k: int = 10,
):
    """Order frontier/camera candidates into a minimum-time open-loop geodesic TSP tour."""
    t0 = time.perf_counter()
    robot_xy = np.asarray(robot_xy, dtype=np.float64)[:2]
    distinct = deduplicate_candidates(candidates, min_sep=min_sep, max_k=max_k)
    if len(distinct) < 2:
        return distinct, dict(
            k=len(distinct), tour_cost_s=0.0, greedy_cost_s=0.0, saved_s=0.0,
            solve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    reachable = safe_grid(grid, resolution, robot_xy, origin, clearance=clearance)
    kept_idx, start_dists, pair_dists = geodesic_matrix(
        reachable, resolution, origin, robot_xy, [c["xy"] for c in distinct]
    )
    if len(kept_idx) == 1:
        idx = kept_idx[0]
        v_eff = max(float(v_max), 0.05)
        cost_s = round(float(start_dists[0]) / v_eff, 2)
        tail = [c for i, c in enumerate(distinct) if i != idx]
        return [distinct[idx]] + tail, dict(
            k=1, tour_cost_s=cost_s, greedy_cost_s=cost_s, saved_s=0.0,
            solve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    if not kept_idx:
        return distinct, dict(
            k=0, tour_cost_s=0.0, greedy_cost_s=0.0, saved_s=0.0,
            solve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    kept = [distinct[i] for i in kept_idx]
    v_eff = max(float(v_max), 0.05)
    w_eff = max(float(w_max), 0.1)
    start_costs = np.empty(len(kept), dtype=np.float64)
    for i, (cand, dist) in enumerate(zip(kept, start_dists)):
        dx, dy = float(cand["xy"][0] - robot_xy[0]), float(cand["xy"][1] - robot_xy[1])
        turn_s = abs(_wrap_angle(math.atan2(dy, dx) - float(robot_yaw))) / w_eff if math.hypot(dx, dy) > 0.1 else 0.0
        start_costs[i] = float(dist) / v_eff + float(yaw_weight) * turn_s
    pair_costs = pair_dists / v_eff
    order, tour_cost, greedy_cost = solve_open_tsp(start_costs, pair_costs)
    ordered = [kept[i] for i in order]
    used = set(kept_idx)
    tail = [c for idx, c in enumerate(distinct) if idx not in used]
    solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stats = dict(
        k=len(kept),
        tour_cost_s=round(tour_cost, 2),
        greedy_cost_s=round(greedy_cost, 2),
        saved_s=round(max(0.0, greedy_cost - tour_cost), 2),
        solve_ms=solve_ms,
    )
    return ordered + tail, stats
