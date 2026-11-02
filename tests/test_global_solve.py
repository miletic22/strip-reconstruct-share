import json
import sys

import numpy as np
import pytest

from strip.contract import Solution
from strip.evaluate import evaluate, validate
from strip.global_solve import (NEG, Compat, Settings, _brute, assignment_decode, contract,
                                global_solve, greedy_dense, greedy_sparse, main,
                                single_page_eval, sinkhorn_marginals, spectral_clusters,
                                affinity, synthetic_compat, compat_top1, tsp_paths)

elkai = pytest.importorskip("elkai")


def path_value(L, path):
    return sum(L[a, b] for a, b in zip(path, path[1:]))


def random_L(n, flips, seed, mirror=True):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(n, n)).astype(np.float32)
    if flips and mirror:   # mirror symmetry
        for i in range(n):
            for j in range(n):
                if (i // 2) < (j // 2):
                    L[j ^ 1, i ^ 1] = L[i, j]
    return Compat.from_dense(L, flips).dense


@pytest.mark.parametrize("flips", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_tsp_matches_brute_force(flips, seed):
    L = random_L(12 if flips else 7, flips, seed)
    best = _brute(L, flips, None)
    path = tsp_paths(L, flips, time_limit=2)[0]
    assert len(path) == len(best)
    if flips:
        assert sorted(v // 2 for v in path) == list(range(len(L) // 2))
    assert path_value(L, path) == pytest.approx(path_value(L, best), abs=1e-3)


def test_tsp_break_cost_gives_optimal_path_cover():
    L = random_L(7, False, 3)
    t = 0.3
    paths = tsp_paths(L, False, break_logodds=t, time_limit=2)
    assert sorted(x for p in paths for x in p) == list(range(7))
    assert all(L[a, b] >= t for p in paths for a, b in zip(p, p[1:]))
    got = sum(path_value(np.maximum(L, t), p) for p in paths) + t * (len(paths) - 1)
    best = path_value(np.maximum(L, t), _brute(L, False, t))
    assert got == pytest.approx(best, abs=1e-3)


def test_ortools_backend_matches_lkh():
    pytest.importorskip("ortools")
    L = random_L(7, False, 1)
    a = tsp_paths(L, False, backend="ortools", time_limit=1)[0]
    b = tsp_paths(L, False, backend="lkh", time_limit=1)[0]
    assert path_value(L, a) == pytest.approx(path_value(L, b), abs=1e-3)
    Lf = random_L(10, True, 1)
    c = tsp_paths(Lf, True, backend="ortools", time_limit=1)[0]
    assert sorted(v // 2 for v in c) == list(range(5))
    assert path_value(Lf, c) == pytest.approx(path_value(Lf, _brute(Lf, True, None)), abs=1e-3)


@pytest.mark.parametrize("flips", [False, True])
def test_greedy_sparse_equals_solver_assemble(flips):
    L = random_L(40 if flips else 30, flips, 7, mirror=False)   # no ties: order is unique
    C = Compat.from_dense(L, flips)
    for t in [NEG, 0.5]:
        a = greedy_dense(C, t)
        b = greedy_sparse(C, t, k=C.n - 1)
        norm = lambda chains: sorted(tuple(c) for c in chains)
        if flips:   # a chain and its mirror are the same answer
            canon = lambda c: min(tuple(c), tuple(x ^ 1 for x in reversed(c)))
            norm = lambda chains: sorted(canon(c) for c in chains)
        assert norm(a) == norm(b)


def test_compat_sparse_matches_dense():
    L = random_L(30, False, 2)
    C = Compat.from_dense(L)
    idx, val = C.candidates(29)
    S = Compat.from_topk(idx, val, floor=C.floor)
    nodes = np.array([3, 7, 1, 20])
    assert np.allclose(S.sub(nodes), C.sub(nodes))
    i, j = np.array([0, 5, 9]), np.array([4, 5, 2])
    assert np.allclose(S.value(i, j), C.value(i, j))


def test_sinkhorn_rows_and_columns_balance():
    C = Compat.from_dense(random_L(25, False, 4))
    idx, P, pe, ps = sinkhorn_marginals(C, end_logodds=0.0, tau=1.0, k=24, iters=200)
    assert np.allclose(P.sum(axis=1) + pe, 1, atol=1e-4)
    col = np.bincount(idx[idx >= 0], weights=P[idx >= 0], minlength=25)
    assert np.allclose(col + ps, 1, atol=1e-4)
    chains = assignment_decode(idx, P, pe, ps)
    assert sorted(x for c in chains for x in c) == list(range(25))


def test_contract_expand_round_trip():
    C = Compat.from_dense(random_L(20, True, 5), True)
    chains = [[0, 2, 5], [7, 8], [10], [13, 15, 16, 18]]
    cc, expand = contract(C, chains)
    assert cc.n == 8
    assert expand([[0]]) == [[0, 2, 5]]
    assert expand([[1]]) == [[4, 3, 1]]                 # reversed and turned
    assert cc.dense[0, 2] == C.dense[5, 7]


def test_spectral_clusters_partition():
    ids, C, gt, _ = synthetic_compat([20] * 15, 0.9, seed=1)
    parts = spectral_clusters(affinity(C), 60)
    allnodes = np.sort(np.concatenate(parts))
    assert (allnodes == np.arange(C.n)).all()
    assert max(map(len, parts)) <= 60


def perfect_compat(page_sizes, flip_prob, seed=3):
    """True joins (and their mirrors) at +4, everything else at -4 + small noise."""
    ids, C, gt, orient = synthetic_compat(page_sizes, 1.0, seed=seed, flip_prob=flip_prob,
                                          orient_strength=3.0)
    rng = np.random.default_rng(seed)
    L = rng.normal(-4, 0.1, (C.n, C.n)).astype(np.float32)
    pos = {p: k for k, p in enumerate(ids)}
    node = (lambda p: 2 * pos[p] + gt.pieces[p].flipped) if flip_prob else (lambda p: pos[p])
    for page in gt.pages.values():
        for a, b in zip(page.strip_ids, page.strip_ids[1:]):
            L[node(a), node(b)] = 4.0
            if flip_prob:
                L[node(b) ^ 1, node(a) ^ 1] = 4.0
    return ids, Compat.from_dense(L, flip_prob > 0), gt, orient


@pytest.mark.parametrize("method", ["greedy", "tsp", "sinkhorn"])
@pytest.mark.parametrize("flip_prob", [0.0, 0.3])
def test_perfect_compat_gives_perfect_reconstruction(method, flip_prob):
    ids, C, gt, orient = perfect_compat([12, 9, 15], flip_prob)
    s = Settings(method=method, break_logodds=0.0, time_limit=2, strategy="single",
                 sinkhorn_with_flips=True)
    sol = global_solve(ids, C, flip_prob > 0, s, orient=orient)
    validate(sol, set(ids))
    r = evaluate(gt, sol)
    assert r["neighbor_accuracy"] == 1.0
    assert r["join_precision"] == 1.0
    assert r["perfect_page_rate"] == 1.0
    assert r["flip_accuracy"] == 1.0
    assert all(0 <= p <= 1 for _, _, p in sol.joins)
    sp = single_page_eval(gt, ids, C, s, orient)
    assert sp["mean"] == 1.0


def test_cluster_strategy_and_sparse_input():
    ids, C, gt, _ = synthetic_compat([25] * 12, 0.95, seed=2, topk=10)
    assert not C.is_dense
    for strategy in ["cluster", "single"]:
        s = Settings(method="tsp", strategy=strategy, max_cluster=80, break_logodds=NEG,
                     time_limit=2)
        sol = global_solve(ids, C, False, s)
        validate(sol, set(ids))
        assert len(sol.chains) == 1
        assert evaluate(gt, sol)["neighbor_accuracy"] > 0.85
    sol = global_solve(ids, C, False, Settings(method="greedy", break_logodds=NEG))
    assert evaluate(gt, sol)["neighbor_accuracy"] > 0.85


def test_synthetic_top1_is_controlled():
    ids, C, gt, _ = synthetic_compat([30] * 10, 0.8, seed=0)
    assert compat_top1(C, gt, ids) == pytest.approx(0.8, abs=0.08)


def test_cli_per_page_and_mixed(tmp_path, monkeypatch, capsys):
    ids, C, gt, _ = perfect_compat([8, 6], 0.0, seed=4)
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "manifest.json").write_text(json.dumps(
        {"version": 1, "scenario": {"flips_possible": False},
         "pieces": [{"id": p, "file": f"pieces/{p}.jpg"} for p in ids]}))
    gt.save(ds / "ground_truth.json")
    np.savez(tmp_path / "c.npz", ids=np.array(ids), L=C.dense)
    for extra in [[], ["--mixed", "--break", "0"]]:
        out = tmp_path / f"sol{len(extra)}.json"
        monkeypatch.setattr(sys, "argv", ["x", str(ds), str(tmp_path / "c.npz"), str(out),
                                          "--method", "tsp", "--time-limit", "1", *extra])
        main()
        r = evaluate(gt, Solution.load(out))
        assert r["neighbor_accuracy"] == 1.0
    assert "single-page tsp: 1.0000" in capsys.readouterr().out


def test_cli_single_page_without_ground_truth(tmp_path, monkeypatch):
    ids, C, gt, _ = synthetic_compat([37], 0.8, seed=2, flip_prob=0.5)
    ds = tmp_path / "ds"                                  # real material: no ground_truth.json
    ds.mkdir()
    (ds / "manifest.json").write_text(json.dumps(
        {"version": 1, "scenario": {}, "pieces": [{"id": p, "file": f"pieces/{p}.jpg"} for p in ids]}))
    np.savez(tmp_path / "c.npz", ids=np.array(ids), L=C.dense)
    chains = {}
    for flag in ["--single-page", "--mixed"]:
        out = tmp_path / f"sol{flag}.json"
        monkeypatch.setattr(sys, "argv", ["x", str(ds), str(tmp_path / "c.npz"), str(out),
                                          "--method", "tsp", "--time-limit", "1", flag])
        main()
        chains[flag] = Solution.load(out).chains
    assert len(chains["--single-page"]) == 1 and sorted(chains["--single-page"][0]) == sorted(ids)
    assert len(chains["--mixed"]) > 1                     # the default break cuts the one page
    assert evaluate(gt, Solution.load(tmp_path / "sol--single-page.json"))["neighbor_accuracy"] > 0.7


def test_mcmc_marginals_on_easy_and_ambiguous_pages():
    from strip.global_solve import mcmc_marginals, page_posterior
    ids, C, gt, _ = perfect_compat([10], 0.0, seed=1)
    post = page_posterior(C.dense, steps=4000, n_chains=3)
    assert post["map_mass"] > 0.9
    assert min(post["join_marginals"]) > 0.9
    # two equally good readings: swapping the two middle pieces costs nothing
    L = np.full((4, 4), -5.0)
    L[0, 1] = L[1, 2] = L[2, 3] = 5.0
    L[0, 2] = L[2, 1] = L[1, 3] = 5.0
    np.fill_diagonal(L, -np.inf)
    post = mcmc_marginals(L, [[0, 1, 2, 3], [0, 2, 1, 3]], steps=6000)
    assert 0.3 < post["marginals"][0, 1] < 0.7
    assert post["entropy_bound"] > 1.0


def test_mcmc_confidence_in_solution():
    ids, C, gt, _ = perfect_compat([10, 8], 0.0, seed=2)
    sol = global_solve(ids, C, False, Settings(method="tsp", break_logodds=0.0, time_limit=1,
                                               confidence="mcmc"))
    assert all(p > 0.9 for _, _, p in sol.joins)


def test_sinkhorn_refused_with_flips():
    ids, C, gt, orient = perfect_compat([6, 5], 0.3)
    with pytest.raises(ValueError):
        global_solve(ids, C, True, Settings(method="sinkhorn"), orient=orient)


def test_drop_strips_and_gap_flags_count_missing():
    from strip.global_solve import drop_strips, gap_flags
    ids, C, gt, _ = perfect_compat([10, 10], 0.0, seed=5)
    ids2, L2, gt2, dropped = drop_strips(ids, C.dense, gt, 0.2, seed=1)
    assert len(dropped) == 4 and len(ids2) == 16
    widths = np.full(len(ids2), 21.0)                 # 10 strips of 21 mm = 210 mm
    pos = {p: k for k, p in enumerate(ids2)}
    for page in gt2.pages.values():
        present = [pos[p] for p in page.strip_ids if p is not None]
        n_missing = sum(p is None for p in page.strip_ids)
        g = gap_flags(L2, [present], widths, 210.0, gap_logodds=0.0, by_count=False)
        assert g["chains"][0]["est_missing"] == n_missing
        # outlier mode: every flagged join really spans a missing strip (true joins score +4)
        assert all(L2[f["after"], f["before"]] < 0 for f in g["flags"])
        g = gap_flags(L2, [present], widths, 210.0)          # by count: weakest joins
        assert len(g["flags"]) + g["chains"][0]["unlocated"] == n_missing


def test_twins_detected_and_content_accuracy():
    from strip.global_solve import add_twins, content_accuracy, detect_twins, solve_with_twins
    ids, C, gt, _ = perfect_compat([8, 7], 0.0, seed=6)
    ids2, L2, gt2, content, twin_of = add_twins(ids, C.dense, gt, 1.0, noise=0.05, seed=0)
    pos = {p: k for k, p in enumerate(ids2)}
    truth = {tuple(sorted((pos[a], pos[b]))) for a, b in twin_of.items()}
    found = {tuple(sorted(p)) for p in detect_twins(Compat.from_dense(L2), k=6, tau=0.8)}
    assert found <= truth and len(found) >= 0.7 * len(truth)    # page-end strips are harder
    sol = solve_with_twins(ids2, L2, sorted(found), Settings(method="tsp", break_logodds=0.0,
                                                             time_limit=1))
    validate(sol, set(ids2))
    assert content_accuracy(gt2, sol, content) >= 0.8     # missed twins cost a little


def test_distractors_left_unjoined_by_break_cost():
    from strip.global_solve import add_distractors, distractor_report
    ids, C, gt, _ = perfect_compat([10, 10], 0.0, seed=7)
    ids2, L2, gt2, junk = add_distractors(ids, C.dense, gt, 5, seed=0)
    sol = global_solve(ids2, L2, False, Settings(method="tsp", break_logodds=0.0, time_limit=1))
    assert distractor_report(sol, junk)["junk_joined_rate"] == 0.0
    assert evaluate(gt2, sol)["neighbor_accuracy"] == 1.0


def test_torn_prototype_with_perfect_tears():
    from strip.global_solve import solve_torn, synthetic_torn, torn_eval
    d = synthetic_torn([8] * 3, p_torn=0.5, mu_v=8.0, mu_h=8.0, seed=2)
    e = torn_eval(d, solve_torn(d))
    assert e["tear_join_acc"] == 1.0 and e["columns_exact"] == 1.0
    assert e["fragment_neighbour_acc"] > 0.9


def test_page_cues_stop_chaining_through_blank_margins():
    ids, C, gt, _ = perfect_compat([8, 8], 0.0, seed=8)
    pos = {p: k for k, p in enumerate(ids)}
    pages = list(gt.pages.values())
    a_last, b_first = pos[pages[0].strip_ids[-1]], pos[pages[1].strip_ids[0]]
    L = C.dense.copy()
    L[a_last, b_first] = 3.0                      # blank margins look like a good join
    s = Settings(method="tsp", break_logodds=0.0, time_limit=1, cue_weight=1.0)
    sol = global_solve(ids, L, False, s)
    assert len(sol.chains) == 1                    # edge scores alone chain the pages
    cues = np.array([[0.0] if gt.pieces[p].page_id == pages[0].page_id else [1.0] for p in ids])
    sol = global_solve(ids, L, False, s, page_cues=cues)
    assert len(sol.chains) == 2
    assert evaluate(gt, sol)["page_ari"] == 1.0


def test_group_pages_by_signature_and_width():
    from strip.global_solve import group_pages
    rng = np.random.default_rng(0)
    base = rng.normal(size=(3, 40))                       # three page signatures
    sig = np.repeat(base, 6, axis=0) + rng.normal(0, 0.3, (18, 40))
    sig /= np.linalg.norm(sig, axis=1, keepdims=True)
    chains = [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(6)]   # two fragments per page
    groups = group_pages(chains, sig, np.ones(18), 6.0, min_sim=0.2, shift=0)
    assert sorted(sorted(g) for g in groups) == [[0, 1], [2, 3], [4, 5]]
    # the width cap stops two pages from merging even if their signatures match
    groups = group_pages(chains, np.ones((18, 40)) / np.sqrt(40), np.ones(18), 6.0, shift=0)
    assert all(len(g) <= 2 for g in groups)


def test_review_order_breaks_ties_by_margin():
    from strip.global_solve import review_budget, review_order
    marginal = np.array([1.0, 1.0, 1.0, 0.5])
    margin = np.array([0.9, 0.2, 0.8, 0.6])
    order = review_order(marginal, margin, "tiebreak", 0.05)
    assert list(order) == [3, 1, 2, 0]
    assert list(review_order(marginal, margin)) == [1, 3, 2, 0]   # margin (default)
    assert review_order(marginal, margin, "rank_average")[0] in (1, 3)
    ok = np.array([True, False, True, True])
    assert review_budget(order, ok, 0.99) == 0.5


def test_spectral_clusters_logs_no_convergence_and_raises_other_errors(monkeypatch):
    from scipy.sparse.linalg import ArpackNoConvergence
    import strip.global_solve as gs
    ids, C, gt, _ = synthetic_compat([40, 40, 40], 0.9, seed=0)
    W = affinity(C)

    def no_conv(*a, **k):
        raise ArpackNoConvergence("no convergence", np.zeros(0), np.zeros((0, 0)))
    monkeypatch.setattr(gs, "eigsh", no_conv)
    info = {}
    parts = spectral_clusters(W, 60, info=info)
    assert sorted(np.concatenate(parts).tolist()) == list(range(120))
    assert info["spectral_no_convergence"] >= 1

    def broken(*a, **k):
        raise ValueError("a bug, not a convergence failure")
    monkeypatch.setattr(gs, "eigsh", broken)
    with pytest.raises(ValueError):
        spectral_clusters(W, 60)


def test_turned_signature_reversed_within_own_length():
    from strip.global_solve import _sig_sim, group_pages, reverse_signatures
    rng = np.random.default_rng(1)
    page = rng.normal(size=400)                           # one page's ink profile, in bins
    L = 440                                               # padded to the pile's longest strip
    own = np.array([400, 400, 360, 360])                  # two strips of the page are cut shorter
    S = np.zeros((4, L))
    for k, n in enumerate(own):
        S[k, :n] = page[:n] + rng.normal(0, 0.2, n)
    S[2:, :] = reverse_signatures(S[2:], own[2:])         # ... and scanned upside down
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    R = reverse_signatures(S, own)
    assert _sig_sim(S[:1], R[2:3], 3)[0, 0] > 0.9
    assert _sig_sim(S[:1], S[2:3, ::-1], 3)[0, 0] < 0.5   # whole-vector reversal misses it
    chains = [[0, 1], [2, 3]]
    assert len(group_pages(chains, S, mirror=True, min_sim=0.4, lengths=own)) == 1
    assert len(group_pages(chains, S, mirror=True, min_sim=0.4)) == 2
