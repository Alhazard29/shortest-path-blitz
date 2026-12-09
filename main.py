#!/usr/bin/env python3
"""Fast single-source shortest path solver.

Reads one case from /input/<id>.in and writes one answer per query to
/output/<id>.out.  A case is: N M Q, then M directed edges "u v w"
(non-negative integer weights), then Q queries "s t".  The answer for a
query is the least total weight of a directed path from s to t, or -1
when t is unreachable (0 when s == t).

Method: Dijkstra with a binary heap, run once per distinct source, with
queries grouped by source and the search stopped as soon as every target
of that source is settled.  All arithmetic is exact Python integers, so
answers past 2**53 stay exact.  Distances are kept in one reusable array
whose touched entries are reset after each source, so many sources on a
large graph never pay a full O(N) clear per source.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    """Return the answer text for one case given as raw input bytes."""
    nums = map(int, data.split())
    it = iter(nums)
    n = next(it)
    m = next(it)
    q = next(it)

    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = next(it)
        v = next(it)
        w = next(it)
        adj[u].append((v, w))

    # Group query indices by source, then by target.
    by_source = {}
    for qi in range(q):
        s = next(it)
        t = next(it)
        targets = by_source.get(s)
        if targets is None:
            by_source[s] = {t: [qi]}
        else:
            lst = targets.get(t)
            if lst is None:
                targets[t] = [qi]
            else:
                lst.append(qi)

    ans = [-1] * q
    if m == 0:
        # No edges: only s == t queries are reachable, at distance 0.
        for s, targets in by_source.items():
            if s in targets:
                for qi in targets[s]:
                    ans[qi] = 0
        return "\n".join(map(str, ans)) + "\n"

    dist = [INF] * n
    for s, targets in by_source.items():
        # Queries with s == t are answered 0 without any search.
        same = targets.pop(s, None)
        if same is not None:
            for qi in same:
                ans[qi] = 0
        if not targets:
            continue

        remaining = len(targets)
        dist[s] = 0
        touched = [s]
        heap = [(0, s)]
        push = heappush
        pop = heappop
        while heap and remaining:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            got = targets.get(u)
            if got is not None:
                for qi in got:
                    ans[qi] = d
                remaining -= 1
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    if dist[v] == INF:
                        touched.append(v)
                    dist[v] = nd
                    push(heap, (nd, v))
        for node in touched:
            dist[node] = INF

    return "\n".join(map(str, ans)) + "\n"


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = []
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if not names:
        # No /input case (local runs): read stdin, write stdout.
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    name = sorted(names)[0]
    case_id = name[:-3]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    out = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w") as fh:
        fh.write(out)
    # The grader reads outputs as another user: make the file readable
    # by everyone. (Never chmod the /output directory itself.)
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
