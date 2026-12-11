"""Entry point. Toy diagnostic of recurrent state redundancy in large-beam decoding.

Toy illustration on synthetic data. Inspired by Yang et al., OneLA: Scaling
Linear-Attention Decoding to Large Beams in Generative Recommendation
(arXiv:2609.12399). It does not reproduce their system or any of their numbers.

A plain beam search runs over a tiny gated delta rule layer in which every beam
owns a full recurrent state. Three things are measured on synthetic data.
  (a) Storage for one full state per beam, next to the size of what actually
      differs between beams: the shared post prompt state plus the transition
      records (key, value, two gates, one parent index) on live beam paths.
      This is a byte count of information, not a decoder, and nothing is timed.
  (b) How often global beam selection gives one parent several children, which
      forces extra state copies when every beam owns its state.
  (c) Singular values of (beam state minus gated shared state). Algebraically
      this difference has rank at most the number of decode transitions.

Needs only the Python standard library. If matplotlib is installed it draws
the figure, otherwise a small built in PNG writer is used.
Run from the repo root:  python3 src/run_demo.py
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import plot_fallback  # noqa: E402
import toy_gdn  # noqa: E402

D = 32              # key and value size of the toy head
PROMPT_LEN = 512    # synthetic prompt tokens shared by all beams
LEVELS = 4          # SID tokens per item, so LEVELS - 1 decode transitions
VOCAB = 64          # codebook size per SID level
WIDTHS = [8, 16, 32, 64, 128, 256, 512]
RANK_WIDTH = 64     # beam width used for the rank check
RANK_BEAMS = 4      # number of top final beams checked
BYTES = 4           # fp32 accounting
SEED = 7
OUT_DIR = os.path.join(os.path.dirname(HERE), "results")


def sweep(layer, S0, q0):
    """Beam search at every width, with storage and copy numbers per width."""
    rec_bytes = (2 * D + 3) * BYTES  # key, value, alpha, beta, parent index
    rows = []
    for w in WIDTHS:
        st = toy_gdn.beam_search(layer, S0, q0, w, LEVELS)
        states = max(st["live_states"])
        nodes = max(st["live_nodes"])
        rows.append({
            "width": w,
            "full_kb": states * D * D * BYTES / 1024.0,
            "shared_kb": (D * D * BYTES + nodes * rec_bytes) / 1024.0,
            "nodes": nodes,
            "bound": states * (LEVELS - 1),
            "extra": [1.0 - p / c for p, c in zip(st["parents"], st["children"])],
            "paths": st["paths"],
        })
    return rows


def rank_check(layer, S0, paths):
    """Numeric rank of S_beam minus (product of gates) times S0 at each depth."""
    ok = True
    top_rank = 0
    curves = []
    for i, path in enumerate(paths[:RANK_BEAMS]):
        states = toy_gdn.replay(layer, S0, path[:-1])
        for depth, (S, g) in enumerate(states, start=1):
            diff = [[s - g * s0 for s, s0 in zip(r, r0)] for r, r0 in zip(S, S0)]
            sv = toy_gdn.singular_values(diff)
            rank = sum(1 for x in sv if x > 1e-8 * sv[0])
            ok = ok and rank <= depth
            if depth == LEVELS - 1:
                top_rank = max(top_rank, rank)
            if i == 0:
                curves.append((depth, [max(x / sv[0], 1e-17) for x in sv[:10]]))
    return ok, top_rank, curves


def plot_matplotlib(data, path):
    """Three panel figure with matplotlib (Agg backend), 900 x 504 px."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    plt.rcParams.update({"font.size": 7})
    w = data["widths"]
    sty = ["k-s", "k--o", "k:^"]
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 4.2), dpi=120)
    ax[0].plot(w, data["full_kb"], sty[0], ms=4, label="one full state per beam")
    ax[0].plot(w, data["shared_kb"], sty[1], ms=4, mfc="white",
               label="shared state + live records")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("KB of recurrent state (fp32)")
    ax[0].set_title("(a) state storage", fontsize=8)
    for (step, ys), s in zip(data["extra"], sty):
        ax[1].plot(w, ys, s, ms=4, mfc="white", label="selection step %d" % step)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("extra state copies per beam")
    ax[1].set_title("(b) parents with several children", fontsize=8)
    for a in ax[:2]:
        a.set_xscale("log")
        a.set_xticks(w)
        a.set_xticklabels([str(x) for x in w])
        a.xaxis.set_minor_locator(ticker.NullLocator())
        a.set_xlabel("beam width")
    for (depth, sv), s in zip(data["curves"], sty):
        lab = "after %d transition%s" % (depth, "s" if depth > 1 else "")
        ax[2].semilogy(range(1, len(sv) + 1), sv, s, ms=4, mfc="white", label=lab)
    ax[2].set_ylim(1e-18, 10)
    ax[2].set_xlabel("singular value index")
    ax[2].set_ylabel("singular value / largest")
    ax[2].set_title("(c) beam state minus shared state", fontsize=8)
    for a in ax:
        a.legend(fontsize=6, loc="best")
    fig.suptitle("Toy gated delta rule beam search (synthetic data)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    layer = toy_gdn.ToyLayer(D, LEVELS, VOCAB, SEED)
    S0, q0 = toy_gdn.prefill(layer, PROMPT_LEN, SEED + 1)
    rows = sweep(layer, S0, q0)
    ref = next(r for r in rows if r["width"] == RANK_WIDTH)
    ok, top_rank, curves = rank_check(layer, S0, ref["paths"])
    big = rows[-1]
    data = {
        "widths": [r["width"] for r in rows],
        "full_kb": [r["full_kb"] for r in rows],
        "shared_kb": [r["shared_kb"] for r in rows],
        # selections that are followed by a state transition
        "extra": [(s, [r["extra"][s - 1] for r in rows]) for s in range(1, LEVELS)],
        "curves": curves,
    }
    fig_path = os.path.join(OUT_DIR, "figure.png")
    try:
        plot_matplotlib(data, fig_path)
        renderer = "matplotlib"
    except Exception as err:  # matplotlib missing or broken, use the built in writer
        plot_fallback.render(data, fig_path)
        renderer = "built in PNG writer (%s)" % type(err).__name__
    results = {
        "d_state": D,
        "prompt_len": PROMPT_LEN,
        "sid_levels": LEVELS,
        "beam_max": big["width"],
        "full_state_kb": round(big["full_kb"], 1),
        "shared_rec_kb": round(big["shared_kb"], 1),
        "live_nodes": big["nodes"],
        "beam_x_depth": big["bound"],
        "extra_copy_frac": round(big["extra"][LEVELS - 2], 3),
        "div_rank_max": top_rank,
        "rank_bound": LEVELS - 1,
        "rank_ok": "yes" if ok else "no",
    }
    json_path = os.path.join(OUT_DIR, "results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print("Toy gated delta rule beam search on synthetic data (all sizes are toy choices)")
    print("d=%d, prompt=%d tokens, %d SID levels x %d codes" % (D, PROMPT_LEN, LEVELS, VOCAB))
    print("width  full_state_KB  shared+records_KB  live_records  width*depth  extra_copies_step%d"
          % (LEVELS - 1))
    for r in rows:
        print("%5d  %13.1f  %17.1f  %12d  %11d  %19.3f" % (
            r["width"], r["full_kb"], r["shared_kb"], r["nodes"], r["bound"], r["extra"][LEVELS - 2]))
    print("rank of (beam state minus gated shared state), top %d beams at width %d:"
          % (RANK_BEAMS, RANK_WIDTH))
    print("  max %d after %d transitions, every depth within its bound: %s"
          % (top_rank, LEVELS - 1, "yes" if ok else "no"))
    print("figure drawn with %s, runtime %.1f s" % (renderer, time.time() - t0))
    print("wrote %s and %s" % (json_path, fig_path))


if __name__ == "__main__":
    main()
