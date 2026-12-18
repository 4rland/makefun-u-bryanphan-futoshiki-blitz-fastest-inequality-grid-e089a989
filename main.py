"""Futoshiki solver: bitmask domains, queue-driven propagation, MRV search.

Propagation rules, applied to a fixed point whenever a domain shrinks:
  * a singleton cell removes its value from every row/column peer;
  * for a < b, b keeps only values above min(a) and a keeps only values
    below max(b) -- so inequality bounds travel through empty cells;
  * a value that fits in only one cell of a row/column (hidden single)
    is assigned to that cell.
Branching picks the open cell with the fewest candidates (MRV).
"""
import os

# Per-N tables cached across the puzzles of a batch: peers[i] is the tuple of
# cells sharing a row or column with cell i (cells are indexed r * N + c),
# units are the 2N rows and columns.
_TABLES = {}


def tables_for(n):
    tables = _TABLES.get(n)
    if tables is None:
        peers = []
        for r in range(n):
            for c in range(n):
                ps = [r * n + cc for cc in range(n) if cc != c]
                ps += [rr * n + c for rr in range(n) if rr != r]
                peers.append(tuple(ps))
        units = [tuple(r * n + c for c in range(n)) for r in range(n)]
        units += [tuple(r * n + c for r in range(n)) for c in range(n)]
        tables = (peers, units)
        _TABLES[n] = tables
    return tables


def solve(n, grid, ineq):
    """grid: flat list of N*N ints (0 = empty). ineq: list of (a, b), a < b.
    Returns the solved flat list of values."""
    m = n * n
    full = (1 << n) - 1
    peers, units = tables_for(n)
    greater = [[] for _ in range(m)]  # greater[a]: cells that must exceed a
    smaller = [[] for _ in range(m)]  # smaller[b]: cells that must be below b
    for a, b in ineq:
        greater[a].append(b)
        smaller[b].append(a)
    # Inequality degree per cell, the MRV tie-break: branching on a cell
    # tied into many inequalities propagates furthest.
    degree = [len(greater[i]) + len(smaller[i]) for i in range(m)]
    # keep_gt[v]: values > v; keep_lt[v]: values < v (value v is bit v-1).
    keep_gt = [full & ~((1 << v) - 1) for v in range(n + 1)]
    keep_lt = [(1 << (v - 1)) - 1 if v else 0 for v in range(n + 1)]

    dom0 = [full] * m
    seed = []
    for i, v in enumerate(grid):
        if v:
            dom0[i] = 1 << (v - 1)
            seed.append(i)
    for a, b in ineq:
        seed.append(a)
        seed.append(b)

    def propagate(dom, stack):
        """Shrink domains in place to the propagation fixed point.
        Returns False on contradiction."""
        inq = bytearray(m)
        for i in stack:
            inq[i] = 1
        while True:
            while stack:
                i = stack.pop()
                inq[i] = 0
                d = dom[i]
                if d & (d - 1) == 0:  # singleton: clear value from peers
                    nd_bit = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            pd &= nd_bit
                            if not pd:
                                return False
                            dom[p] = pd
                            if not inq[p]:
                                inq[p] = 1
                                stack.append(p)
                # Inequality bounds through this cell, filled or not.
                gt = keep_gt[(d & -d).bit_length()]  # neighbours above min(d)
                for b in greater[i]:
                    bd = dom[b]
                    nb = bd & gt
                    if nb != bd:
                        if not nb:
                            return False
                        dom[b] = nb
                        if not inq[b]:
                            inq[b] = 1
                            stack.append(b)
                lt = keep_lt[d.bit_length()]  # neighbours below max(d)
                for a in smaller[i]:
                    ad = dom[a]
                    na = ad & lt
                    if na != ad:
                        if not na:
                            return False
                        dom[a] = na
                        if not inq[a]:
                            inq[a] = 1
                            stack.append(a)
            # Hidden singles: a value fitting in one cell of a unit goes
            # there. once/twice bit tricks find values occurring once.
            changed = False
            for unit in units:
                once = 0
                twice = 0
                for i in unit:
                    d = dom[i]
                    twice |= once & d
                    once |= d
                if once != full:  # some value has nowhere to go
                    return False
                singles = once & ~twice
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                changed = True
                                if not inq[i]:
                                    inq[i] = 1
                                    stack.append(i)
                            break
            if not changed:
                return True

    def search(dom):
        # MRV: open cell with fewest candidates; among two-candidate cells
        # (the usual branch point) prefer the one with the most inequality
        # neighbours, whose assignment propagates furthest.
        best = -1
        best_cnt = n + 1
        best_deg = -1
        for i, d in enumerate(dom):
            cnt = d.bit_count()
            if cnt > 1 and (cnt < best_cnt or (cnt == 2 == best_cnt
                                               and degree[i] > best_deg)):
                best_cnt = cnt
                best_deg = degree[i]
                best = i
        if best < 0:
            return dom  # every cell decided
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best]):
                solved = search(child)
                if solved is not None:
                    return solved
        return None

    if not propagate(dom0, seed):
        raise ValueError("unsolvable puzzle")
    solved = search(dom0)
    return [d.bit_length() for d in solved]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if not os.path.isdir(in_dir) and os.path.isdir("input"):
        in_dir = "input"
        out_dir = "output"
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        grid = nums[pos:pos + m]
        pos += m
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        solved = solve(n, grid, ineq)
        for r in range(n):
            lines.append(" ".join(map(str, solved[r * n:(r + 1) * n])))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
