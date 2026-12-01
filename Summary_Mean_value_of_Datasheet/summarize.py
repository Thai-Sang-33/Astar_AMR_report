"""Aggregate amr_astar_dataset.csv (one row per mission) into amr_astar_summary.csv (one row per configuration).
Usage: python summarize.py [dataset.csv]"""
import sys, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "amr_astar_dataset.csv"
d = pd.read_csv(src)
d = d[d.trial >= 0]                      # trial = -1 marks the single default-UI run (reported separately in the table)
key = ["H", "W", "rho_nom", "r", "T_mem"]  # one configuration = map x density x sensor radius x memory horizon
g = d.groupby(key)
s = g.agg(n_total=("ok", "size"), n_completed=("ok", "sum"), rho_actual=("rho_act", "mean")).reset_index()
c = d[d.ok].groupby(key).agg(R_mean=("R", "mean"), eta_mean=("eta", "mean"), kappa_mean=("kappa", "mean"),
                              t_mean_ms=("t_mean_ms", "mean"), t_total_ms=("t_total_ms", "mean"),
                              eta_max=("eta", "max")).reset_index()   # averages use completed missions only
s = s.merge(c, on=key)
s.to_csv("amr_astar_summary.csv", index=False)
print(len(s), "configurations written to amr_astar_summary.csv")
