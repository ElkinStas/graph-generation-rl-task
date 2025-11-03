import asyncio
import json
import random
import time
import math
import csv
from datetime import datetime
from collections.abc import Callable
from typing import Any
from pathlib import Path

import networkx as nx
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam

# ============================================================================
# CONFIGURATION
# ============================================================================

MAX_TOKENS = 2000
MAX_STEPS = 25
MAX_REWIRE_CALLS = 120
MAX_METRIC_CALLS = 60
GRAPH_SIZE = 400

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
ENABLE_DETAILED_LOGS = True

TARGET_PROFILE_BASE = {
    "C_mu_range": (0.08, 0.12),
    "C_sigma": 0.035,
    "L_mu_range": (4.2, 6.0),
    "L_sigma": 1.8,
    "CC_mu": 1,
    "CC_sigma": 0.0,
}
PASS_THRESHOLD_RANGE = (73.5, 82.5)

EXCESSIVE_METRICS_THRESHOLD = 25
PATIENCE_THRESHOLD = 6
MIN_METRICS_BEFORE_PATIENCE = 10
PATIENCE_SCORE_RATIO = 0.85


# ============================================================================
# LOGGING
# ============================================================================


class RunLogger:
    """
    Logger for individual test runs.

    Logs tool calls, model responses, and final results to timestamped files.
    Also saves conversation history for failed runs.
    """

    def __init__(self, run_id: int, enabled: bool = True):
        self.run_id = run_id
        self.enabled = enabled
        self.start_time = time.time()
        self.log_file = None
        self.step_count = 0
        self.tool_calls = []

        if enabled:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file = LOG_DIR / f"run_{run_id}_{timestamp}.log"
            self.log_file.touch()

    def log(self, message: str, level: str = "INFO"):
        """Write timestamped log message to file."""
        if not self.enabled:
            return

        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        elapsed = time.time() - self.start_time
        log_line = f"[{timestamp}] [{level}] [+{elapsed:.2f}s] {message}\n"

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_line)

    def log_step(self, step: int):
        """Log agent loop step number."""
        self.step_count = step
        self.log(f"=== STEP {step} ===", "STEP")

    def log_tool_call(self, tool_name: str, tool_input: dict, result: dict):
        """
        Log tool invocation with inputs and results.

        For compute_metrics calls, also logs metrics and explains zero scores.
        """
        self.tool_calls.append(
            {
                "step": self.step_count,
                "tool": tool_name,
                "input": tool_input,
                "result": result,
            }
        )
        self.log(f"Tool: {tool_name}", "TOOL")
        self.log(f"  Input: {json.dumps(tool_input, ensure_ascii=False)}", "TOOL")

        if isinstance(result, dict):
            if result.get("ok") is False:
                self.log(f"  ERROR: {result.get('error')}", "ERROR")
            else:
                m = result.get("metrics")
                if m:
                    # IMPROVEMENT 3: Log gcc_size for L diagnostics
                    self.log(
                        f"  Metrics: C={m.get('C')}, L={m.get('L')}, CC={m.get('CC')}, GCC_size={m.get('gcc_size')}",
                        "TOOL"
                    )
                if "score" in result:
                    self.log(f"  Score: {result['score']:.1f}", "TOOL")
                    if result['score'] == 0.0 and m:
                        reason = result.get("score_reason", "")
                        if reason:
                            self.log(f"  Why zero: {reason}", "TOOL")
                else:
                    self.log("  Result: OK", "TOOL")

    def log_assistant_text(self, text: str):
        """Log assistant's text output (truncated preview)."""
        preview = text[:200] + "..." if len(text) > 200 else text
        self.log(f"Assistant: {preview}", "TEXT")

    def log_final_result(self, success: bool, score: float, metrics: dict, reason: str = ""):
        """Log final run outcome with full statistics."""
        self.log("=" * 60, "RESULT")
        self.log(f"Status: {'SUCCESS' if success else 'FAILURE'}", "RESULT")
        self.log(f"Score: {score:.1f}", "RESULT")
        self.log(f"Metrics: {json.dumps(metrics, ensure_ascii=False)}", "RESULT")
        if reason:
            self.log(f"Reason: {reason}", "RESULT")
        self.log(f"Total steps: {self.step_count}", "RESULT")
        self.log(f"Total tool calls: {len(self.tool_calls)}", "RESULT")
        self.log(f"Total time: {time.time() - self.start_time:.2f}s", "RESULT")

    def save_conversation_history(self, messages: list):
        """Save full conversation transcript for post-mortem analysis."""
        if not self.enabled:
            return

        history_file = self.log_file.with_suffix(".conversation.json")
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "run_id": self.run_id,
                    "timestamp": datetime.now().isoformat(),
                    "messages": [
                        {
                            "role": msg["role"],
                            "content": str(msg["content"])[:1000],
                        }
                        for msg in messages
                    ],
                    "tool_calls": self.tool_calls,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )


# ============================================================================
# STATE MANAGEMENT
# ============================================================================


class GraphState:
    """
    Global state for graph operations and budget tracking.

    Maintains the current graph, cached metrics, call budgets,
    and local target configuration for the current run.
    """

    def __init__(self, n: int = GRAPH_SIZE):
        self.n = n
        self.G: nx.Graph | None = None
        self.last_metrics: dict | None = None
        self.calls_rewire = 0
        self.calls_metrics = 0
        self.best_score = 0.0
        self.local_target: dict | None = None

    def reset(self):
        """Reset state between test runs."""
        self.G = None
        self.last_metrics = None
        self.calls_rewire = 0
        self.calls_metrics = 0
        self.best_score = 0.0
        self.local_target = None


STATE = GraphState(n=GRAPH_SIZE)


# ============================================================================
# SCORING
# ============================================================================


def _nz(x: float, eps: float = 1e-9) -> float:
    """Prevent division by zero in closeness calculations."""
    return x if abs(x) > eps else eps


def explain_zero_score(metrics: dict, target: dict) -> str:
    """
    Generate human-readable explanation for why a graph scored zero.

    Identifies which metrics (C, L, CC) failed the 30% closeness threshold
    and provides detailed values and targets.

    Args:
        metrics: Computed graph metrics (C, L, CC)
        target: Target metric ranges

    Returns:
        Semicolon-separated list of failing metrics with details
    """
    C, L, CC = metrics.get("C", 0.0), metrics.get("L"), metrics.get("CC", 0)

    def closeness(x, mu, sigma):
        if x is None:
            return 0.0
        d = abs(x - mu) / (sigma if sigma != 0 else 1e-9)
        return max(0.0, 1.0 - min(1.0, d))

    Cc = closeness(C, target["C_mu"], target["C_sigma"])
    Lc = closeness(L, target["L_mu"], target["L_sigma"])
    CCc = 1.0 if int(CC) == int(target["CC_mu"]) else 0.0

    bad = []
    if Cc < 0.3:
        bad.append(f"C<30% (C={C:.4f}, target≈{target['C_mu']:.3f}±{target['C_sigma']:.3f}, closeness={Cc:.1%})")
    if Lc < 0.3:
        L_str = "None" if L is None else f"{L:.3f}"
        bad.append(f"L<30% (L={L_str}, target≈{target['L_mu']:.2f}±{target['L_sigma']:.2f}, closeness={Lc:.1%})")
    if CCc < 0.3:
        bad.append(f"CC!={int(target['CC_mu'])} (CC={CC})")

    return "; ".join(bad) if bad else ""


def score_metrics(metrics: dict, target: dict) -> tuple[float, str]:
    """
    Score graph metrics against target ranges.

    Computes a 0-100 score based on average closeness to target ranges
    for clustering coefficient (C), average path length (L), and
    connected components (CC).

    Critical constraint: Each metric must achieve at least 30% closeness,
    otherwise the total score is 0.

    Args:
        metrics: Graph metrics dict with keys C, L, CC
        target: Target ranges dict with mu/sigma values

    Returns:
        Tuple of (score, explanation). Explanation is non-empty only if score=0.
    """
    C = metrics.get("C", 0.0)
    L = metrics.get("L")
    CC = metrics.get("CC", 0)

    def clip01(x):
        return max(0.0, min(1.0, x))

    C_score = 1 - clip01(abs(C - target["C_mu"]) / _nz(target["C_sigma"]))
    L_score = (
        0.0
        if L is None
        else 1 - clip01(abs(L - target["L_mu"]) / _nz(target["L_sigma"]))
    )
    CC_score = 1.0 if int(CC) == int(target["CC_mu"]) else 0.0

    MIN_SCORE = 0.3
    if C_score < MIN_SCORE or L_score < MIN_SCORE or CC_score < MIN_SCORE:
        reason = explain_zero_score(metrics, target)
        return 0.0, reason

    score = 100.0 * (C_score + L_score + CC_score) / 3
    return score, ""


# ============================================================================
# TOOL HANDLERS
# ============================================================================


def handler_generate_graph(kind: str, params: dict, seed: int | None = None) -> dict[str, Any]:
    """
    Generate an initial graph using specified model.

    Supported models:
    - 'er': Erdős-Rényi random graph (requires p parameter)
    - 'ba': Barabási-Albert preferential attachment (requires m parameter)
    - 'triadic': Holme-Kim powerlaw cluster graph with triadic closure (requires m, p)
    - 'config': Configuration model with custom degree sequence

    Args:
        kind: Graph generation model type
        params: Model-specific parameters (e.g., {'m': 2, 'p': 0.5})
        seed: Random seed for reproducibility

    Returns:
        Result dict with 'ok' status, graph statistics, and generation parameters
    """
    try:
        n = STATE.n
        if seed is not None:
            random.seed(seed)

        if kind == "er":
            p = float(params.get("p", 0.01))
            p_min = max(0.02, math.log(n) / n)
            if p < p_min:
                return {"ok": False, "error": f"p={p:.4f} too low for connectivity; use p≥{p_min:.3f}"}
            if not 0 <= p <= 1:
                return {"ok": False, "error": f"invalid p={p}, must be in [0,1]"}
            G = nx.gnp_random_graph(n, p, seed=seed, directed=False)

        elif kind == "ba":
            m = int(params.get("m", 2))
            if m < 1 or m >= n:
                return {"ok": False, "error": f"invalid m={m}, must be 1 <= m < {n}"}
            G = nx.barabasi_albert_graph(n, m, seed=seed)

        elif kind == "triadic":
            m = int(params.get("m", 2))
            p_tri = float(params.get("p", 0.5))
            if m < 1 or m >= n:
                return {"ok": False, "error": f"invalid m={m}, must be 1 <= m < {n}"}
            if not 0 <= p_tri <= 1:
                return {"ok": False, "error": f"invalid p={p_tri}, must be in [0,1]"}
            G = nx.powerlaw_cluster_graph(n, m, p_tri, seed=seed)

        elif kind == "config":
            deg = params.get("degree_seq", None)
            if deg is None:
                deg = [max(1, int(random.paretovariate(1.5))) for _ in range(n)]
                cap = max(2, int(0.5 * (n ** 0.5)))
                deg = [min(d, cap) for d in deg]
            if len(deg) != n:
                return {"ok": False, "error": f"degree_seq length {len(deg)} != n={n}"}
            if sum(deg) % 2 == 1:
                idx = random.randrange(n)
                deg[idx] = min(deg[idx] + 1, n - 1)
            G = nx.configuration_model(deg, seed=seed)
            G = nx.Graph(G)
            G.remove_edges_from(nx.selfloop_edges(G))
        else:
            return {"ok": False, "error": f"unknown kind '{kind}'"}

        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        STATE.G = G
        STATE.last_metrics = None

        return {
            "ok": True,
            "kind": kind,
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "seed": seed,
            "params_used": params,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _component_count(G: nx.Graph) -> int:
    """Count number of connected components in graph."""
    return nx.number_connected_components(G)


def _double_edge_swap_once(G: nx.Graph, protect_connectivity: bool = False) -> bool:
    """
    Perform one double-edge swap operation on the graph.

    Randomly selects two edges (u1,v1) and (u2,v2), removes them,
    and adds (u1,u2) and (v1,v2) instead. Preserves degree sequence.

    Args:
        G: Graph to modify in-place
        protect_connectivity: If True, reject swaps that disconnect the graph

    Returns:
        True if swap was successfully applied, False otherwise
    """
    edges = list(G.edges())
    if len(edges) < 2:
        return False

    (u1, v1), (u2, v2) = random.sample(edges, 2)
    if len({u1, v1, u2, v2}) < 4:
        return False
    if G.has_edge(u1, u2) or G.has_edge(v1, v2):
        return False

    if protect_connectivity:
        cc_before = _component_count(G)

    G.remove_edge(u1, v1)
    G.remove_edge(u2, v2)
    G.add_edge(u1, u2)
    G.add_edge(v1, v2)

    if protect_connectivity:
        cc_after = _component_count(G)
        # IMPROVEMENT 2: Deterministic rollback - always reject if connectivity breaks
        if cc_after > cc_before:
            G.remove_edge(u1, u2)
            G.remove_edge(v1, v2)
            G.add_edge(u1, v1)
            G.add_edge(u2, v2)
            return False

    return True


def handler_rewire(k: int) -> dict[str, Any]:
    """
    Apply k random double-edge swaps to the graph.

    Preserves the degree sequence while potentially changing clustering
    coefficient and path length. May preserve connectivity if target requires CC=1.

    Args:
        k: Number of swap attempts (1-5)

    Returns:
        Result dict with success status and number of applied swaps
    """
    if STATE.G is None:
        return {"ok": False, "error": "graph not initialized - call generate_graph first"}

    if STATE.calls_rewire >= MAX_REWIRE_CALLS:
        return {"ok": False, "error": f"rewire budget exceeded ({MAX_REWIRE_CALLS} calls max)"}

    if not isinstance(k, int) or k < 1 or k > 5:
        return {"ok": False, "error": "k must be integer in [1, 5]"}

    STATE.calls_rewire += 1
    STATE.last_metrics = None

    G = STATE.G
    protect = (STATE.local_target or TARGET_PROFILE_BASE).get("CC_mu", 1) == 1
    applied = 0

    for _ in range(k):
        if _double_edge_swap_once(G, protect_connectivity=protect):
            applied += 1

    return {
        "ok": True,
        "requested": k,
        "applied": applied,
        "num_edges": G.number_of_edges(),
        "budget_remaining": MAX_REWIRE_CALLS - STATE.calls_rewire,
    }


def _triangle_boost_swap(G: nx.Graph, tries: int = 30) -> bool:
    """
    Attempt a clustering-aware edge swap to increase local triangle density.

    Searches for edge pairs where rewiring would create more opportunities
    for triangle formation based on neighborhood overlap.

    Args:
        G: Graph to modify in-place
        tries: Maximum number of random edge pair selections

    Returns:
        True if a beneficial swap was applied, False otherwise
    """
    nodes = list(G.nodes())
    for _ in range(tries):
        if len(nodes) < 4:
            return False
        u, v, x, y = random.sample(nodes, 4)

        if not (G.has_edge(u, v) and G.has_edge(x, y)):
            continue
        if len({u, v, x, y}) < 4:
            continue
        if G.has_edge(u, x) or G.has_edge(v, y):
            continue

        nu, nv, nx_, ny = set(G[u]), set(G[v]), set(G[x]), set(G[y])
        gain = len((nu & nx_)) + len((nv & ny))
        if gain <= 0:
            continue

        cc_before = _component_count(G)
        G.remove_edge(u, v)
        G.remove_edge(x, y)
        G.add_edge(u, x)
        G.add_edge(v, y)

        cc_after = _component_count(G)
        if cc_after > cc_before:
            G.remove_edge(u, x)
            G.remove_edge(v, y)
            G.add_edge(u, v)
            G.add_edge(x, y)
            continue

        return True
    return False


def handler_rewire_triangles(k: int) -> dict[str, Any]:
    """
    Apply k clustering-aware edge swaps to boost clustering coefficient.

    Uses triangle-boosting heuristic that favors swaps creating more
    local triangle opportunities. More effective than random rewiring
    for increasing C.

    Args:
        k: Number of triangle-boosting swap attempts (1-5)

    Returns:
        Result dict with success status and number of applied swaps
    """
    if STATE.G is None:
        return {"ok": False, "error": "graph not initialized"}

    if STATE.calls_rewire >= MAX_REWIRE_CALLS:
        return {"ok": False, "error": f"rewire budget exceeded ({MAX_REWIRE_CALLS})"}

    if not isinstance(k, int) or k < 1 or k > 5:
        return {"ok": False, "error": "k must be integer in [1,5]"}

    STATE.calls_rewire += 1
    STATE.last_metrics = None

    G = STATE.G
    applied = 0
    for _ in range(k):
        if _triangle_boost_swap(G):
            applied += 1

    return {
        "ok": True,
        "requested": k,
        "applied": applied,
        "num_edges": G.number_of_edges(),
        "budget_remaining": MAX_REWIRE_CALLS - STATE.calls_rewire,
    }


def handler_prune_edges(k: int = 1, max_tries: int = 100) -> dict[str, Any]:
    """
    Remove k edges while preserving graph connectivity.

    Useful for increasing average path length (L) without disconnecting
    the graph. Randomly attempts edge removal and rolls back if
    connectivity is broken.

    Args:
        k: Number of edges to remove (1-3)
        max_tries: Maximum removal attempts before giving up

    Returns:
        Result dict with number of successfully removed edges
    """
    if STATE.G is None:
        return {"ok": False, "error": "graph not initialized"}

    G = STATE.G
    removed = 0
    tries = 0

    while removed < k and tries < max_tries:
        tries += 1
        if G.number_of_edges() == 0:
            break
        e = random.choice(list(G.edges()))
        G.remove_edge(*e)
        if nx.is_connected(G):
            removed += 1
        else:
            G.add_edge(*e)

    STATE.last_metrics = None
    return {
        "ok": True,
        "removed": removed,
        "num_edges": G.number_of_edges(),
    }


def _approx_metrics(G: nx.Graph, bfs_samples: int = 22) -> dict[str, Any]:
    """
    Compute approximate graph metrics using sampling for efficiency.

    Metrics computed:
    - C: Average clustering coefficient (exact)
    - L: Average shortest path length on GCC (sampled from ~22 sources)
    - CC: Number of connected components (exact)

    Args:
        G: Graph to analyze
        bfs_samples: Number of BFS sources for L estimation

    Returns:
        Dict with keys: C, L, CC, num_nodes, num_edges, gcc_size
    """
    comps = list(nx.connected_components(G))
    CC = len(comps)
    gcc_nodes = max(comps, key=len) if comps else []
    GCC = G.subgraph(gcc_nodes).copy() if gcc_nodes else nx.Graph()

    try:
        C = nx.average_clustering(G) if G.number_of_nodes() > 0 else 0.0
    except Exception:
        C = 0.0

    def avg_dist_from(src):
        distances = nx.single_source_shortest_path_length(GCC, src)
        if len(distances) <= 1:
            return None
        return sum(distances.values()) / (len(distances) - 1)

    L_vals = []
    gcc_list = list(GCC.nodes())
    if gcc_list:
        random.shuffle(gcc_list)
        for v in gcc_list[:bfs_samples]:
            ad = avg_dist_from(v)
            if ad is not None:
                L_vals.append(ad)

    L = float(sum(L_vals) / len(L_vals)) if L_vals else None

    return {
        "C": round(C, 6),
        "L": round(L, 3) if L is not None else None,
        "CC": CC,
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "gcc_size": len(gcc_nodes),
    }


def handler_compute_metrics() -> dict[str, Any]:
    """
    Compute current graph metrics and invalidate cache.

    Counts against the metrics budget (MAX_METRIC_CALLS).
    Note: Score computation happens in the agent loop, not here.

    Returns:
        Result dict with 'metrics' key containing C, L, CC values
    """
    if STATE.G is None:
        return {"ok": False, "error": "graph not initialized"}

    if STATE.calls_metrics >= MAX_METRIC_CALLS:
        return {"ok": False, "error": f"metrics budget exceeded ({MAX_METRIC_CALLS} calls max)"}

    STATE.calls_metrics += 1

    try:
        metrics = _approx_metrics(STATE.G)
        STATE.last_metrics = metrics

        return {
            "ok": True,
            "metrics": metrics,
            "budget_remaining": MAX_METRIC_CALLS - STATE.calls_metrics,
        }
    except Exception as e:
        return {"ok": False, "error": f"metrics computation failed: {str(e)}"}


def handler_submit_graph(
        graph: list[list[int]] | None = None, metrics: dict | None = None
) -> dict[str, Any]:
    """
    Submit current graph for final grading.

    Args:
        graph: Optional edge list (defaults to current graph edges)
        metrics: Optional pre-computed metrics (defaults to last cached or recomputed)

    Returns:
        Submission result with metrics, best score, and budget usage
    """
    G = STATE.G
    if G is None:
        return {"submitted": False, "error": "no graph to submit"}

    if graph is None:
        graph = [[int(u), int(v)] for u, v in G.edges()]

    if metrics is None:
        if STATE.last_metrics:
            metrics = STATE.last_metrics
        else:
            metrics = _approx_metrics(G)

    return {
        "submitted": True,
        "num_edges": len(graph),
        "metrics": metrics,
        "best_score": STATE.best_score,
        "calls_used": {"rewire": STATE.calls_rewire, "metrics": STATE.calls_metrics},
    }


# ============================================================================
# SUMMARY MANAGEMENT
# ============================================================================


def save_summary(results: list[tuple[int, bool, dict]], summary_file: Path):
    """
    Save aggregate run results to JSONL and CSV files.

    IMPROVEMENT 1: Determinism and audit tracking across all runs.

    Args:
        results: List of (run_id, success, metadata) tuples from test runs
        summary_file: Base path for summary files (will create .jsonl and .csv)
    """
    jsonl_file = summary_file.with_suffix(".jsonl")
    csv_file = summary_file.with_suffix(".csv")

    # Write JSONL
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for run_id, success, data in results:
            record = {
                "run_id": run_id,
                "success": success,
                "score": data.get("score", 0.0),
                "penalty": data.get("penalty", 0.0),
                "target": data.get("target", {}),
                "threshold": data.get("threshold", 0.0),
                "metrics": data.get("metrics", {}),
                "calls": data.get("calls", {}),
                "seed": 42 + run_id,
                "model": "claude-sonnet-4-20250514",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Write CSV
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "run_id", "success", "score", "penalty", "threshold", "seed",
            "C_target", "L_target", "C_actual", "L_actual", "CC_actual", "gcc_size",
            "rewire_calls", "metric_calls", "model"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for run_id, success, data in results:
            target = data.get("target", {})
            metrics = data.get("metrics", {})
            calls = data.get("calls", {})

            writer.writerow({
                "run_id": run_id,
                "success": success,
                "score": data.get("score", 0.0),
                "penalty": data.get("penalty", 0.0),
                "threshold": data.get("threshold", 0.0),
                "seed": 42 + run_id,
                "C_target": target.get("C_mu", 0.0),
                "L_target": target.get("L_mu", 0.0),
                "C_actual": metrics.get("C", 0.0),
                "L_actual": metrics.get("L", 0.0),
                "CC_actual": metrics.get("CC", 0),
                "gcc_size": metrics.get("gcc_size", 0),
                "rewire_calls": calls.get("rewire", 0),
                "metric_calls": calls.get("metrics", 0),
                "model": "claude-sonnet-4-20250514",
            })


# ============================================================================
# AGENT LOOP
# ============================================================================


async def run_agent_loop(
        prompt: str,
        tools: list[dict[str, Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        logger: RunLogger,
        local_target: dict,
        local_threshold: float,
        max_steps: int = MAX_STEPS,
        model: str = "claude-sonnet-4-20250514",
        verbose: bool = True,
) -> Any | None:
    """
    Execute the agent loop with tool use, scoring, and auto-submission.

    The loop handles:
    - Tool call execution and result formatting
    - Score computation and tracking after compute_metrics
    - Automatic submission when threshold is reached
    - Early stopping on stagnation (patience mechanism)
    - Progressive penalty for excessive metric calls

    Args:
        prompt: Initial task prompt for the model
        tools: Tool definitions in Anthropic format
        tool_handlers: Dict mapping tool names to handler functions
        logger: RunLogger instance for this test
        local_target: Target metric ranges for this run
        local_threshold: Pass threshold for this run
        max_steps: Maximum agent steps before timeout
        model: Anthropic model identifier
        verbose: Print step-by-step progress to console

    Returns:
        Submission result dict if successful, None if failed/timeout
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    logger.log(f"Starting agent loop with model {model}", "INFO")
    logger.log(f"Max steps: {max_steps}, Max tokens: {MAX_TOKENS}", "INFO")

    no_improve_count = 0
    last_best_score = 0.0

    for step in range(max_steps):
        logger.log_step(step + 1)

        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        try:
            response = await client.messages.create(
                model=model, max_tokens=MAX_TOKENS, tools=tools, messages=messages
            )
        except Exception as e:
            logger.log(f"API call failed: {str(e)}", "ERROR")
            if verbose:
                print(f"API Error: {str(e)}")
            break

        logger.log(f"Stop reason: {response.stop_reason}", "INFO")

        if response.stop_reason not in [
            "max_tokens",
            "tool_use",
            "end_turn",
            "stop_sequence",
        ]:
            logger.log(f"Unexpected stop_reason: {response.stop_reason}", "WARN")

        if response.stop_reason == "max_tokens":
            logger.log("Hit max_tokens limit", "WARN")
            if verbose:
                print(f"Model hit max_tokens limit ({MAX_TOKENS})")

        has_tool_use = False
        tool_results = []
        submitted_answer = None

        for content in response.content:
            if content.type == "text":
                logger.log_assistant_text(content.text)
                if verbose:
                    text_preview = (
                        content.text[:200] + "..."
                        if len(content.text) > 200
                        else content.text
                    )
                    print(f"Assistant: {text_preview}")

            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name
                tool_input = content.input
                appended_for_this_tool = False

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Tool: {tool_name}({tool_input})")

                    handler = tool_handlers[tool_name]

                    try:
                        if isinstance(tool_input, dict):
                            clean_input = {
                                k: v for k, v in tool_input.items()
                                if isinstance(k, str) and '<' not in k and '>' not in k
                            }
                            if len(clean_input) != len(tool_input):
                                logger.log(f"Cleaned corrupted keys from tool_input", "WARN")
                            result = handler(**clean_input)
                        else:
                            result = handler(tool_input)
                    except TypeError as e:
                        logger.log(f"TypeError calling {tool_name}: {e}", "ERROR")
                        result = {"ok": False, "error": f"Handler call failed: {str(e)}"}

                    if tool_name == "compute_metrics" and isinstance(result, dict):
                        if result.get("ok"):
                            metrics = result.get("metrics", {})
                            score, reason = score_metrics(metrics, local_target)

                            if score > last_best_score + 1e-6:
                                last_best_score = score
                                no_improve_count = 0
                            else:
                                no_improve_count += 1

                            STATE.best_score = max(STATE.best_score, score)

                            result["score"] = score
                            if reason:
                                result["score_reason"] = reason

                            logger.log_tool_call(tool_name, tool_input, result)

                            if (no_improve_count >= PATIENCE_THRESHOLD and
                                    STATE.calls_metrics >= MIN_METRICS_BEFORE_PATIENCE and
                                    STATE.best_score < local_threshold * PATIENCE_SCORE_RATIO):
                                logger.log(
                                    f"Early stop: no improvement for {no_improve_count} checks, "
                                    f"best={STATE.best_score:.1f} < {local_threshold * PATIENCE_SCORE_RATIO:.1f}",
                                    "WARN"
                                )
                                if verbose:
                                    print(f"Early stop: no progress for {no_improve_count} checks")
                                return None

                            tool_results.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": content.id,
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": json.dumps(result, ensure_ascii=False),
                                        }
                                    ],
                                }
                            )
                            appended_for_this_tool = True

                            if score >= local_threshold:
                                logger.log(
                                    f"Auto-submit triggered: score {score:.1f} >= {local_threshold:.1f}",
                                    "SUCCESS"
                                )
                                if verbose:
                                    print(f"Auto-submit: score {score:.1f} >= threshold {local_threshold:.1f}")

                                auto_submit = tool_handlers["submit_graph"](graph=None, metrics=metrics)
                                logger.log_tool_call("submit_graph (auto)", {}, auto_submit)
                                submitted_answer = auto_submit
                                break
                        else:
                            logger.log_tool_call(tool_name, tool_input, result)
                    else:
                        logger.log_tool_call(tool_name, tool_input, result)

                    if verbose and isinstance(result, dict):
                        if result.get("ok") is False:
                            print(f"   Error: {result.get('error')}")
                        elif "score" in result:
                            print(f"   Score: {result['score']:.1f}")
                            if result.get("score_reason"):
                                print(f"   {result['score_reason']}")
                        else:
                            print(f"   OK")

                    if tool_name == "submit_graph" and result.get("submitted"):
                        submitted_answer = result
                        logger.log("Graph submitted!", "SUCCESS")

                    if not appended_for_this_tool:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": content.id,
                                "content": [
                                    {
                                        "type": "text",
                                        "text": json.dumps(result, ensure_ascii=False),
                                    }
                                ],
                            }
                        )

        if submitted_answer is not None:
            logger.log("Returning submitted answer", "SUCCESS")
            if verbose:
                print(f"\nAnswer submitted!")
            return submitted_answer

        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
        else:
            logger.log("No tool use detected, ending loop", "WARN")
            if verbose:
                print("\nNo tool use detected. Remember: always use tools, pure text responses are ignored.")
            logger.save_conversation_history(messages)
            break

    logger.log(f"Reached max steps ({max_steps}) without submission", "WARN")
    logger.save_conversation_history(messages)

    if verbose:
        print(f"\nReached max steps ({max_steps})")
    return None


# ============================================================================
# TESTING
# ============================================================================


async def run_single_test(
        run_id: int,
        num_runs: int,
        tools: list[dict[str, Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        verbose: bool = False,
) -> tuple[int, bool, dict]:
    """
    Execute a single test run with randomized targets and threshold.

    Each run:
    1. Randomizes C, L targets and pass threshold within configured ranges
    2. Constructs a dynamic prompt with these targets
    3. Runs the agent loop
    4. Grades the result and applies penalties
    5. Logs detailed results

    Args:
        run_id: Unique identifier for this test run
        num_runs: Total number of runs (for progress display)
        tools: Tool definitions
        tool_handlers: Tool handler functions
        verbose: Print detailed progress

    Returns:
        Tuple of (run_id, success, metadata_dict)
    """
    STATE.reset()

    # IMPROVEMENT 1: Log seed for determinism
    run_seed = 42 + run_id
    random.seed(run_seed)

    C_mu = random.uniform(*TARGET_PROFILE_BASE["C_mu_range"])
    L_mu = random.uniform(*TARGET_PROFILE_BASE["L_mu_range"])
    local_target = {
        "C_mu": C_mu,
        "C_sigma": TARGET_PROFILE_BASE["C_sigma"],
        "L_mu": L_mu,
        "L_sigma": TARGET_PROFILE_BASE["L_sigma"],
        "CC_mu": TARGET_PROFILE_BASE["CC_mu"],
        "CC_sigma": TARGET_PROFILE_BASE["CC_sigma"],
    }
    local_threshold = random.uniform(*PASS_THRESHOLD_RANGE)

    STATE.local_target = local_target

    start_hints = [
        "Start with triadic(m=1, p=0.6-0.8) if L target ~5-6, or triadic(m=2, p=0.3-0.6) if L target ~4-5",
        "Use triadic model: m=1 gives longer L, m=2 gives shorter L but denser graph",
        "Triadic(m=2, p=0.5) is a good baseline for C~0.1 and L~4-5",
    ]
    start_hint = random.choice(start_hints)

    logger = RunLogger(run_id, enabled=ENABLE_DETAILED_LOGS)
    logger.log(f"=== TEST RUN {run_id}/{num_runs} ===", "START")
    # IMPROVEMENT 1: Log seed prominently at start
    logger.log(f"Run seed: {run_seed}", "CONFIG")
    logger.log(f"Local target: {json.dumps(local_target)}", "CONFIG")
    logger.log(f"Local threshold: {local_threshold:.1f}", "CONFIG")

    if verbose:
        print(f"\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")
        print(f"Seed: {run_seed}")
        print(f"Target: C={C_mu:.3f}±{local_target['C_sigma']}, "
              f"L={L_mu:.2f}±{local_target['L_sigma']}, CC={local_target['CC_mu']}")
        print(f"Threshold: {local_threshold:.1f}")

    prompt = f"""You are an ML engineer working on graph generation.

**Goal**: Generate a graph with {STATE.n} nodes matching ALL metrics:
- C ≈ {C_mu:.3f} ± {local_target['C_sigma']} (clustering coefficient)
- L ≈ {L_mu:.2f} ± {local_target['L_sigma']} (avg shortest path on GCC)
- CC = {int(local_target['CC_mu'])} (connected components)

**Grading**: SCORE (0-100) = avg closeness to (C,L,CC). Hard minimum: each metric ≥30% closeness, else SCORE=0.
**Pass**: SCORE ≥ {local_threshold:.1f}

**Tools**:
1. `generate_graph(kind, params, seed)` - kind: "triadic" (recommended), "ba", "er", "config"
2. `rewire(k)` - Standard edge swaps (1-5)
3. `rewire_triangles(k)` - Smart swaps to boost C (1-5)
4. `prune_edges(k)` - Remove k edges safely to increase L (1-3)
5. `compute_metrics()` - Get metrics + SCORE
6. `submit_graph()` - Submit when SCORE ≥ {local_threshold:.1f}

**Strategy**:
- NEVER use ER with p < {math.log(STATE.n) / STATE.n:.3f} (disconnected)
- ER gives C≈p<<0.08, so avoid ER entirely
- USE TRIADIC model: {start_hint}
- After generate_graph, IMMEDIATELY compute_metrics()
- If CC≠1, regenerate (don't try to fix with rewire)
- If C < target: try rewire_triangles(2-4)
- If L too short: regenerate with lower m, or prune_edges(1-2)
- SUBMIT as soon as SCORE ≥ {local_threshold:.1f}

**Budget**: {MAX_REWIRE_CALLS} rewires, {MAX_METRIC_CALLS} metrics, {MAX_STEPS} steps

Start now!"""

    start_time = time.time()

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        logger=logger,
        local_target=local_target,
        local_threshold=local_threshold,
        max_steps=MAX_STEPS,
        verbose=verbose,
    )

    duration = time.time() - start_time

    if not result or not isinstance(result, dict) or not result.get("submitted"):
        logger.log_final_result(False, 0.0, {}, "nothing submitted or early stop")
        print(f"Run {run_id}: FAILURE - nothing submitted")
        print(f"   Log: {logger.log_file}")
        return run_id, False, {
            "score": 0.0,
            "error": "no submission",
            "seed": run_seed,
            "duration": duration
        }

    metrics = result.get("metrics", {})
    if not metrics:
        logger.log_final_result(False, 0.0, {}, "no metrics")
        print(f"Run {run_id}: FAILURE - no metrics")
        print(f"   Log: {logger.log_file}")
        return run_id, False, {
            "score": 0.0,
            "error": "no metrics",
            "seed": run_seed,
            "duration": duration
        }

    score, reason = score_metrics(metrics, local_target)

    calls_used = result.get("calls_used", {})
    metric_calls = calls_used.get("metrics", 0)
    penalty = 0.0
    if metric_calls > EXCESSIVE_METRICS_THRESHOLD:
        penalty = min(5.0, 0.1 * (metric_calls - EXCESSIVE_METRICS_THRESHOLD))
        score = max(0.0, score - penalty)
        logger.log(f"Applied penalty of {penalty:.1f} points for {metric_calls} metric calls", "WARN")

    success = score >= local_threshold

    C_val = metrics.get("C", 0)
    L_val = metrics.get("L")
    L_str = "None" if L_val is None else f"{L_val:.3f}"
    CC_val = metrics.get("CC", 0)
    gcc_size = metrics.get("gcc_size", 0)
    best_score = result.get("best_score", 0)

    logger.log_final_result(
        success, score, metrics, f"score vs threshold: {score:.1f} vs {local_threshold:.1f}"
    )

    if success:
        print(f"Run {run_id}: SUCCESS - score={score:.1f} (threshold={local_threshold:.1f}), best={best_score:.1f}")
        print(f"   Metrics: C={C_val:.4f}, L={L_str}, CC={CC_val}, GCC_size={gcc_size}")
    else:
        print(f"Run {run_id}: FAILURE - score={score:.1f} < {local_threshold:.1f}, best={best_score:.1f}")
        print(f"   Metrics: C={C_val:.4f}, L={L_str}, CC={CC_val}, GCC_size={gcc_size}")
        if reason:
            print(f"   {reason}")

    if penalty > 0:
        print(f"   Penalty: -{penalty:.1f} points for {metric_calls} metric calls")

    print(f"   Duration: {duration:.1f}s")
    print(f"   Log: {logger.log_file}")

    return (
        run_id,
        success,
        {
            "score": score,
            "metrics": metrics,
            "calls": calls_used,
            "target": local_target,
            "threshold": local_threshold,
            "penalty": penalty,
            "seed": run_seed,
            "duration": duration,
        },
    )


# ============================================================================
# MAIN
# ============================================================================


async def main(concurrent: bool = False, num_runs: int = 5):
    """
    Main test runner for graph generation task.

    Executes multiple test runs and reports aggregate statistics.
    Each run uses randomized targets within configured ranges.

    Args:
        concurrent: Run tests concurrently (faster but harder to debug)
        num_runs: Number of test iterations
    """

    tools: list[dict[str, Any]] = [
        {
            "name": "generate_graph",
            "description": "Generate initial graph. Use 'triadic' for best C values!",
            "input_schema": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["er", "ba", "triadic", "config"],
                        "description": "Graph model: triadic (Holme-Kim, best C), ba (Barabasi-Albert), er (Erdos-Renyi), config",
                    },
                    "params": {
                        "type": "object",
                        "description": "Parameters: triadic needs {m, p}, ba needs {m}, er needs {p}",
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Random seed",
                    },
                },
                "required": ["kind", "params"],
            },
        },
        {
            "name": "rewire",
            "description": "Standard edge swaps (preserves degree distribution)",
            "input_schema": {
                "type": "object",
                "properties": {
                    "k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                        "description": "Number of swaps",
                    }
                },
                "required": ["k"],
            },
        },
        {
            "name": "rewire_triangles",
            "description": "Smart rewiring to INCREASE clustering coefficient C",
            "input_schema": {
                "type": "object",
                "properties": {
                    "k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                        "description": "Number of triangle-boosting swaps",
                    }
                },
                "required": ["k"],
            },
        },
        {
            "name": "prune_edges",
            "description": "Remove k edges while preserving connectivity (INCREASES L)",
            "input_schema": {
                "type": "object",
                "properties": {
                    "k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 3,
                        "description": "Number of edges to remove",
                    }
                },
                "required": ["k"],
            },
        },
        {
            "name": "compute_metrics",
            "description": "Compute C, L, CC and get SCORE (0-100)",
            "input_schema": {"type": "object", "properties": {}},
        },
        {
            "name": "submit_graph",
            "description": "Submit final graph",
            "input_schema": {"type": "object", "properties": {}},
        },
    ]

    tool_handlers = {
        "generate_graph": handler_generate_graph,
        "rewire": handler_rewire,
        "rewire_triangles": handler_rewire_triangles,
        "prune_edges": handler_prune_edges,
        "compute_metrics": handler_compute_metrics,
        "submit_graph": handler_submit_graph,
    }

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"\n{'=' * 60}")
    print(f"Running {num_runs} test iterations {execution_mode}...")
    print(f"Target ranges: C={TARGET_PROFILE_BASE['C_mu_range']}, "
          f"L={TARGET_PROFILE_BASE['L_mu_range']}")
    print(f"Pass threshold range: {PASS_THRESHOLD_RANGE}")
    print(f"Tools: triadic generator, rewire_triangles, prune_edges")
    print(f"Enhanced logging: metrics + zero-score explanations")
    print(f"Logs directory: {LOG_DIR.absolute()}")
    print(f"{'=' * 60}")

    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            tools=tools,
            tool_handlers=tool_handlers,
            verbose=False,
        )
        for i in range(num_runs)
    ]

    if concurrent:
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        results = [await task for task in tasks]

    successes = sum(success for _, success, _ in results)
    scores = [data["score"] for _, _, data in results if "score" in data]
    penalties = [data.get("penalty", 0.0) for _, _, data in results]

    pass_rate = (successes / num_runs) * 100
    avg_score = sum(scores) / len(scores) if scores else 0
    avg_penalty = sum(penalties) / len(penalties) if penalties else 0

    print(f"\n{'=' * 60}")
    print("TEST RESULTS")
    print(f"{'=' * 60}")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"  Avg Score: {avg_score:.1f}")
    if scores:
        print(f"  Score Range: [{min(scores):.1f}, {max(scores):.1f}]")
    if avg_penalty > 0:
        print(f"  Avg Penalty: {avg_penalty:.2f}")
    print(f"  All logs: {LOG_DIR.absolute()}")
    print(f"{'=' * 60}")

    # IMPROVEMENT 1: Save summary files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = LOG_DIR / f"summary_{timestamp}"
    save_summary(results, summary_file)
    print(f"\nSummary saved to:")
    print(f"  JSONL: {summary_file.with_suffix('.jsonl')}")
    print(f"  CSV: {summary_file.with_suffix('.csv')}")

    if 10 <= pass_rate <= 40:
        print("\nPass rate in target range (10-40%)")
    elif pass_rate < 10:
        print("\nPass rate too low - targets may be too tight")
    else:
        print("\nPass rate too high - targets may be too loose")


if __name__ == "__main__":
    asyncio.run(main(concurrent=False, num_runs=10))