import csv, random, itertools, sys, time
from amr_core import *
# usage: python sweep.py                -> full sweep, writes amr_astar_dataset.csv
#        python sweep.py 20x34 40x68    -> only these maps, writes ds_20x34_40x68.csv
ARGS = sys.argv[1:]
MAPS = [tuple(map(int, a.split("x"))) for a in ARGS] or [(20, 34), (40, 68), (60, 100), (100, 150)]
OUTFILE = ("ds_%s.csv" % "_".join(ARGS)) if ARGS else "amr_astar_dataset.csv"
RHOS = [0.01, 0.03, 0.05, 0.08]
RADII = [1, 2, 3, 4]
TMEMS = [0, 10, 15]
NTR, REPS = 20, 3
fields = ["H", "W", "rho_nom", "rho_act", "r", "T_mem", "trial", "ok", "R", "eta", "kappa", "t_mean_ms", "t_total_ms", "ticks", "c_act", "c_opt", "n_exp", "n_base"]
out = open(OUTFILE, "w", newline=""); wr = csv.DictWriter(out, fields); wr.writeheader()
def best_of(w, hid, r, tm, copt):
    best = None
    for _ in range(REPS):
        m = run_mission(w, hid, r, tm, copt)
        if best is None or m["t_total_ms"] < best["t_total_ms"]: best = m
    return best
t0 = time.time()
for H, Wd in MAPS:
    w = World(H, Wd)
    # static reference (rho = 0)
    m = best_of(w, set(), 1, 0, w.omniscient(set()))
    wr.writerow(dict(H=H, W=Wd, rho_nom=0, rho_act=0, r=1, T_mem=0, trial=0, n_base=w.N_base, **{k: m[k] for k in m if k in fields}))
    for rho in RHOS:
        layouts = []
        for tr in range(NTR):
            rng = random.Random(f"{H}x{Wd}|{rho}|{tr}")
            layouts.append(w.sample_hidden(rho, rng))
        for r, tm in itertools.product(RADII, TMEMS):
            for tr, (hid, copt) in enumerate(layouts):
                m = best_of(w, hid, r, tm, copt)
                wr.writerow(dict(H=H, W=Wd, rho_nom=rho, rho_act=len(hid) / len(w.free), r=r, T_mem=tm, trial=tr, n_base=w.N_base, **{k: m[k] for k in m if k in fields}))
        out.flush()
        print(H, Wd, rho, "done %.0fs" % (time.time() - t0), flush=True)
out.close()
