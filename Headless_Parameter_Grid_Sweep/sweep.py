import csv, itertools, random, sys, time
from amr_core import World, run_mission
# usage: python sweep.py              -> full sweep, writes amr_astar_dataset.csv
#        python sweep.py 20x34 40x68  -> only these maps, writes ds_20x34_40x68.csv
ARGS = sys.argv[1:]
MAPS = [tuple(map(int, a.split("x"))) for a in ARGS] or [(20, 34), (40, 68), (60, 100), (100, 150)]
RHOS, RADII, TMEMS, NTR, REPS = [0.01, 0.03, 0.05, 0.08], [1, 2, 3, 4], [0, 10, 15], 20, 3
FIELDS = "H W rho_nom rho_act r T_mem trial ok R eta kappa t_mean_ms t_total_ms ticks c_act c_opt n_exp n_base".split()

def best_of(*args):       # runs are deterministic, so the fastest of REPS repeats only removes timing noise
    return min((run_mission(*args) for _ in range(REPS)), key=lambda m: m["t_total_ms"])

t0 = time.time()
with open("ds_%s.csv" % "_".join(ARGS) if ARGS else "amr_astar_dataset.csv", "w", newline="") as out:
    wr = csv.DictWriter(out, FIELDS); wr.writeheader()
    for H, Wd in MAPS:
        w = World(H, Wd)
        for rho in [0] + RHOS:                          # rho = 0: one obstacle-free reference mission (r = 1, T_mem = 0)
            ref = rho == 0
            layouts = [w.sample_hidden(rho, random.Random(f"{H}x{Wd}|{rho}|{i}")) for i in range(1 if ref else NTR)]
            for r, tm in itertools.product([1] if ref else RADII, [0] if ref else TMEMS):
                for i, (hid, c_opt) in enumerate(layouts):
                    wr.writerow(dict(H=H, W=Wd, rho_nom=rho, rho_act=len(hid) / len(w.free) or 0, r=r, T_mem=tm, trial=i,
                                     n_base=w.N_base, **best_of(w, hid, r, tm, c_opt)))
            out.flush()
            print(H, Wd, rho, "done %.0fs" % (time.time() - t0), flush=True)
