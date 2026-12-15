#!/usr/bin/env python3
"""
Instance-level statistical recalculations for the DCA reproduction package.

Recomputed from the manuscript's published tables (the authors' own files):

  - Table S2   per-instance knapsack mean gaps (12 instances x 10 algorithms)
               -> instance-level Friedman / Iman-Davenport / Nemenyi analysis
                  with the INSTANCE as the experimental unit (12 blocks, not
                  180 run-level blocks, avoiding pseudoreplication), plus the
                  full instance-level rank matrix
  - Table VI   knapsack ablation -> reconciliation of the penalized-fitness
                  and optimality-gap columns (implied f*, greedy-only
                  capacity excess)
  - Table S3   per-dataset feature counts -> normalised feature-reduction
                  ratios per algorithm
  - S5a/S5b    tuning logs -> realised equal-budget tuning expenditure
                  per algorithm

Running `python recalc_stats.py` regenerates every number documented in
SUMMARY.md (numpy + scipy only). See also rank_matrix.csv,
feature_reduction_ratios.csv and tuning_expenditure.csv.
"""
import numpy as np
from scipy import stats

# ---------------------------------------------------------------- Table S2
algs = ["DCA", "Standard DE", "Standard GA", "GWO", "Binary PSO",
        "ABC", "HHO", "WOA", "Hybrid GA-DCA", "MFO"]
gaps = {
 "DCA":           [0.764,0.380,0.000,2.273,2.863,2.819,6.606,5.792,5.034,8.857,8.641,8.572],
 "Standard DE":   [2.619,2.657,1.678,5.636,6.046,5.228,10.388,10.789,10.303,15.299,15.972,15.608],
 "Standard GA":   [5.226,3.986,3.902,3.021,3.451,3.358,7.223,6.559,6.385,11.804,11.568,11.465],
 "GWO":           [13.736,16.340,16.394,21.388,20.862,21.558,25.010,25.152,23.506,27.274,26.514,26.535],
 "Binary PSO":    [3.570,3.440,2.120,7.706,8.592,8.137,14.368,14.434,13.625,19.371,19.031,19.035],
 "ABC":           [13.905,15.403,16.080,21.322,22.237,22.962,25.487,24.557,24.625,20.980,19.240,19.089],
 "HHO":           [12.044,12.829,11.307,18.181,18.742,19.289,23.706,22.282,21.787,26.725,24.992,25.823],
 "WOA":           [17.154,20.053,19.158,22.224,22.446,21.890,25.400,26.350,24.579,27.697,27.799,26.812],
 "Hybrid GA-DCA": [8.621,7.224,6.161,11.626,13.427,12.675,20.365,20.820,20.412,23.749,23.478,22.836],
 "MFO":           [12.808,13.968,16.243,20.788,20.923,21.110,24.807,24.843,23.541,27.287,26.919,26.712],
}
X = np.array([gaps[a] for a in algs])           # (10, 12)
n_inst, k = X.shape[1], X.shape[0]

# cross-check against main-text Table III mean gaps
print("== Table III consistency (mean gap over 12 instances) ==")
for i, a in enumerate(algs):
    print(f"  {a:<15} {X[i].mean():8.3f}")

# instance-level ranks (1 = best = lowest mean gap); ascending ranks on gap
R = np.apply_along_axis(stats.rankdata, 0, X)    # lowest gap -> rank 1
Rbar = R.mean(axis=1)
print("\n== Instance-level rank matrix (rows = algorithms, cols = 12 instances, 1=best) ==")
cols = ["KP50-11","KP50-22","KP50-33","KP100-11","KP100-22","KP100-33",
        "KP200-11","KP200-22","KP200-33","KP400-11","KP400-22","KP400-33"]
print("  algorithm        " + " ".join(f"{c:>9}" for c in cols) + "   mean rank")
for i, a in enumerate(algs):
    print(f"  {a:<15} " + " ".join(f"{r:9.0f}" for r in R[i]) + f"   {Rbar[i]:6.3f}")

n = n_inst
chi2F = 12.0*n/(k*(k+1)) * np.sum((Rbar - (k+1)/2)**2)
FF    = (n-1)*chi2F / (n*(k-1) - chi2F)
p_chi = stats.chi2.sf(chi2F, k-1)
p_F   = stats.f.sf(FF, k-1, (n-1)*(k-1))
print(f"\n== Friedman, instance-level (n={n} blocks, k={k} algorithms) ==")
print(f"  chi2_F           = {chi2F:.4f}   df = {k-1}")
print(f"  p (chi2 approx)  = {p_chi:.6e}")
print(f"  Iman-Davenport F = {FF:.4f}   df1={k-1}, df2={(n-1)*(k-1)}")
print(f"  p (Iman-Dav.)    = {p_F:.6e}")

# Nemenyi CD (alpha=0.05), q from two-tailed studentised range / sqrt(2)
q = stats.studentized_range.ppf(1-0.05, k, np.inf)/np.sqrt(2)
CD = q*np.sqrt(k*(k+1)/(6.0*n))
print(f"  Nemenyi q(0.05,k={k}) = {q:.4f}  ->  CD = {CD:.4f} mean ranks")

# what n would reproduce p = 1.381e-281 ?
target = 1.381e-281
x_hi = 4000.0
def chi2_p(x): return stats.chi2.sf(x, k-1)
lo, hi = 100.0, 4000.0
for _ in range(200):
    mid = 0.5*(lo+hi)
    if chi2_p(mid) > target: lo = mid
    else: hi = mid
chi2_needed = 0.5*(lo+hi)
# max achievable chi2 at n blocks (perfectly consistent ranks):
sumsq_max = np.sum((np.arange(1,k+1) - (k+1)/2.0)**2)
chi2_max_n = lambda nn: 12.0*nn/(k*(k+1))*sumsq_max
print(f"\n== Diagnostic: p = 1.381e-281 ==")
print(f"  chi2 needed for that p (df=9): {chi2_needed:.1f}")
print(f"  max possible chi2 with n=12 blocks : {chi2_max_n(12):.1f}  -> p_min = {chi2_p(chi2_max_n(12)):.3e}")
n_equiv = chi2_needed*(k*(k+1))/(12.0*sumsq_max)
print(f"  n blocks implied by that statistic : {n_equiv:.1f}  (~180 = 12 instances x 15 runs)")
denom = n_equiv*(k-1) - chi2_needed
if denom > 0:
    F_equiv = (n_equiv-1)*chi2_needed/denom
    print(f"  (Iman-Dav p at that n: {stats.f.sf(F_equiv, k-1, (n_equiv-1)*(k-1)):.3e})")
else:
    print("  (Iman-Dav p at that n: 0.000e+00, statistic exceeds the attainable chi2)")

# ------------------------------------------------- Table VI reconciliation
print("\n== Table VI reconciliation (knapsack ablation) ==")
rows = [  # variant, mean gap %, mean fitness
 ("DCA - trading only", 4.0286, 2240.9333),
 ("DCA - no pruning",   4.0314, 2240.8667),
 ("DCA - no elitism",   4.2455, 2235.8667),
 ("DCA (full)",         4.2455, 2235.8667),
 ("DCA-R (reset 0.01)", 4.3512, 2233.4000),
 ("DCA - no decoration",9.2848, 2118.2000),
 ("DCA - no trading",  18.1099, 1909.8667),
 ("DCA - greedy only", 18.2555, -571.0000),
 ("Random search",     20.1056, 1858.7333),
 ("DCA - pruning only",25.0678, 1747.4000),
]
rho = 34.0
for name, g, f in rows:
    fstar_impl = f/(1-g/100) if g < 100 else float('nan')
    print(f"  {name:<20} gap={g:8.4f}  fit={f:12.4f}  implied f* = {fstar_impl:10.2f}")
# greedy-only: penalized fit -571; if gap uses TRUE profit of returned solution:
# true profit P = f*(1-gap)  => excess = (P - (-571))/rho
for fstar in [2335.0]:
    P = fstar*(1-0.182555)
    excess = (P - (-571.0))/rho
    print(f"  greedy-only: if f*={fstar}, implied true profit P = {P:.1f}, "
          f"capacity excess = (P-(-571))/rho = {excess:.2f} units")

# ------------------------------------------- Table S3 normalised reduction
print("\n== Table S3 -> normalised feature-reduction ratios (1 - mean_feat/total) ==")
feat = {   # breast/30, wine/13, digits/64, synthetic/120
 "DCA":(9.30,7.50,34.00,52.90), "Standard DE":(7.70,6.20,26.50,39.00),
 "Standard GA":(7.10,6.40,26.80,39.90), "GWO":(6.10,7.90,29.10,20.30),
 "Binary PSO":(6.90,6.20,25.30,38.30), "ABC":(9.70,7.10,31.20,48.30),
 "HHO":(5.50,7.40,26.00,17.30), "WOA":(5.60,8.90,30.30,21.20),
 "Hybrid GA-DCA":(11.90,8.40,34.60,51.80), "MFO":(5.20,7.20,28.20,19.80)}
dims = np.array([30,13,64,120])
hdr = "algorithm        " + "".join(f"{d:>12}" for d in ["breast%","wine%","digits%","synth%"]) + "   mean reduction"
print("  "+hdr)
for a,v in feat.items():
    ratio = np.array(v)/dims*100
    red = 100-ratio
    print(f"  {a:<15} " + "".join(f"{r:12.1f}" for r in red) + f"   {red.mean():7.1f}%")

# ------------------------------------------- tuning expenditure S5a/S5b
print("\n== Equal-budget tuning: realised expenditure per algorithm ==")
cfg_counts = {"DCA":10,"Standard GA":10,"Standard DE":10,"Binary PSO":10,
              "Hybrid GA-DCA":10,"ABC":5,"WOA":3,"MFO":3,"GWO":1,"HHO":1}
for a,c in cfg_counts.items():
    kp = c*5*5000
    fs = c*3*800
    print(f"  {a:<15} configs={c:>2}  knapsack: {c:>2}x5x5000 = {kp:>7,} FE   FS: {c:>2}x3x800 = {fs:>6,} FE")
tot_k = sum(c*5*5000 for c in cfg_counts.values())
tot_f = sum(c*3*800 for c in cfg_counts.values())
print(f"  TOTAL knapsack tuning = {tot_k:,} FE;  TOTAL FS tuning = {tot_f:,} FE")
