from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.signal import find_peaks
from semtm0009 import (simulate, numerical_jacobian, continue_periodic_orbit, configure_figure_output, d_purple, d_green, d_orange, d_red)

#Figures output config
FIGURE_OUTPUT_MODE = "files"
FIGURE_OUTPUT_DIRECTORY = Path(__file__).parent / "figures"
render_figure = configure_figure_output(FIGURE_OUTPUT_MODE, FIGURE_OUTPUT_DIRECTORY)

#Model parameters for the Dupont model of calcium oscillations
#Parameter values
#Concentrations in uM (defined per total cell volume), time in s.
PARAMS = dict(
    beta=0.301,              #saturation function of the receptor for InsP3, 30.1%
    v0=1.0,                  #influx of Ca2+ into the cell(uM/s)
    k=10.0,                  #efflux of Ca2+ out of the cell, kZ (linear in Z) (1/s)
    kf=1.0,                  #nonactivated, leaky transport of Y into Z (1/s)
    v1=7.3,                  #influx from the IP3 sensitive pool (uM/s)
    VM2=65.0, K2=1.0, n=2,   #pumping into the IP3 insensitive store 
    VM3=500.0, KR=2.0, m=2,  #release from that store 
    KA=0.9, p=4,             #activation of the release by cytosolic Ca2+ 
)

#Model equations
#Eq1 and 2
def dupont(t, state, P):
    Z, Y = state
    v2, v3 = fluxes(Z, Y, P)
    dZdt = P["v0"] + P["v1"] * P["beta"] - v2 + v3 + P["kf"] * Y - P["k"] * Z
    dYdt = v2 - v3 - P["kf"] * Y
    return np.array([dZdt, dYdt])

#Eq3
def fluxes(Z, Y, P):
    v2 = P["VM2"] * Z**P["n"] / (P["K2"]**P["n"] + Z**P["n"])
    v3 = (P["VM3"] * Y**P["m"] / (P["KR"]**P["m"] + Y**P["m"])
          * Z**P["p"] / (P["KA"]**P["p"] + Z**P["p"]))
    return v2, v3

#Equilibrium
#adding the two equations
def equilibrium(P):
    Z_star = (P["v0"] + P["v1"] * P["beta"]) / P["k"]
    Y_star = brentq(lambda Y: dupont(0, [Z_star, Y], P)[1], 0.0, 1e4)
    return np.array([Z_star, Y_star])


#Stability
#eigenvalues, trace and determinant of the Jacobian at the equilibrium
def stability(P):
    eq = equilibrium(P)
    J = numerical_jacobian(dupont, eq, P)
    return eq, np.linalg.eigvals(J), np.trace(J), np.linalg.det(J)

#Time series
#Start from the unstimulated rest state (beta = 0)
def timeseries_figures():
    rest = equilibrium({**PARAMS, "beta": 0.0})
    t = np.linspace(0, 10, 5001)                      #0-10 s

    #Stimulation raises beta to 0.301
    sol = simulate(dupont, rest, (0, 10), {**PARAMS, "beta": 0.301}, t_eval=t)
    peaks, _ = find_peaks(sol.y[0], prominence=0.5)    #spikes in Z
    print("beta = 0.301: peak Z", np.round(sol.y[0][peaks].max(), 3),
          "trough Z", np.round(sol.y[0][peaks[0]:].min(), 3),
          "period", np.round(np.diff(sol.t[peaks]).mean(), 2))

    fig, (axZ, axY) = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True, layout="constrained")
    axZ.plot(sol.t, sol.y[0], color=d_purple)         
    axZ.set(ylabel="cytosolic Ca$^{2+}$, Z (µM)", title=r"Step in stimulation to $\beta = 0.301$")
    axY.plot(sol.t, sol.y[1], color=d_green)          
    axY.set(xlabel="time (s)", ylabel="store Ca$^{2+}$, Y (µM)")
    render_figure(fig, "fig_timeseries_beta0301")


    #Response to different stimulus strengths beta
    betas = [0.25, 0.301, 0.5, 0.7, 0.85]
    fig, axes = plt.subplots(len(betas), 1, figsize=(7, 8), sharex=True, sharey=True, layout="constrained")
    for ax, b in zip(axes, betas):
        sol = simulate(dupont, rest, (0, 10), {**PARAMS, "beta": b}, t_eval=t)
        ax.plot(sol.t, sol.y[0], color=d_purple, label="Z (cytosol)")
        ax.plot(sol.t, sol.y[1], color=d_green, label="Y (store)")
        ax.set_title(rf"$\beta = {b}$", fontsize=9)
    axes[0].legend(loc="center right", ncol=2, frameon=False, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.supylabel("Ca$^{2+}$ (µM)")
    render_figure(fig, "fig_timeseries_beta_values")


    #Brute-force scan of long-term behaviour
    #discard the first 150 s (transient), record min Z, max Z and period
    scan_betas = np.linspace(0.0, 0.9, 91)
    scan_times = np.linspace(0.0, 200.0, 200001)
    late = scan_times >= 150
    scan = {}
    for k in [10, 6]:
        cycle_min, cycle_max, cycle_period = [], [], []
        for b in scan_betas:
            Z_late = simulate(dupont, rest, (0, 200), {**PARAMS, "beta": b, "k": k},
                              t_eval=scan_times).y[0, late]
            peaks, _ = find_peaks(Z_late, prominence=0.05)
            cycle_min.append(Z_late.min())
            cycle_max.append(Z_late.max())
            #At rest there are no spikes, so the period is undefined (NaN)
            cycle_period.append(np.diff(scan_times[late][peaks]).mean() if len(peaks) > 1 else np.nan)
        scan[k] = tuple(map(np.array, (cycle_min, cycle_max, cycle_period)))
        firing = ~np.isnan(scan[k][2])
        print(f"k = {k}: oscillations for beta from {scan_betas[firing].min():.2f} to {scan_betas[firing].max():.2f}")

    fig, (axA, axT) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    #long-run behaviour for k = 10 
    cycle_min, cycle_max, cycle_period = scan[10]
    firing = ~np.isnan(cycle_period)
    axA.plot(np.where(firing, np.nan, scan_betas), cycle_max, "-", color=d_purple, lw=2,
             label="steady state (no oscillation)")
    axA.plot(scan_betas[firing], cycle_max[firing], "o", ms=4, color=d_orange, label="spike peak")
    axA.plot(scan_betas[firing], cycle_min[firing], "o", ms=4, mfc="white", color=d_orange,
             label="spike trough")
    axA.set(xlabel=r"stimulus, $\beta$", ylabel="cytosolic Ca$^{2+}$, Z (µM)",
            title=r"Long-run behaviour of Z ($k = 10$ s$^{-1}$)")
    axA.legend(frameon=False, fontsize=8, loc="center left")

    #period for k = 10 and k = 6 
    for k, colour in [(10, d_purple), (6, d_orange)]:
        firing = ~np.isnan(scan[k][2])
        axT.plot(scan_betas[firing], scan[k][2][firing], "o-", ms=3, color=colour, label=f"k = {k} s$^{{-1}}$")
    axT.set(xlabel=r"stimulus, $\beta$", ylabel="period (s)", title="Period of the oscillations", xlim=(0, 0.9))
    axT.legend(frameon=False, fontsize=8)
    render_figure(fig, "fig_period_amplitude_vs_beta")

    return scan_betas, scan[10]      #kept for the bifurcation diagram

#Phase plane
#Plot the nullclines and a trajectory in the Z-Y plane
#equilibrium and trajectory at three values of beta, one panel each
#Direction field - unit arrows showing which way the state moves
def draw_direction_field(ax, model, params, xs, ys):
    X, Y = np.meshgrid(xs, ys)
    DX, DY = model(0, [X, Y], params)      
    speed = np.hypot(DX, DY) + 1e-12       
    ax.quiver(X, Y, DX / speed, DY / speed, color="grey", alpha=0.4)

def phaseplane_figures():
    rest = equilibrium({**PARAMS, "beta": 0.0})
    t = np.linspace(0, 20, 10001)
    ZZ, YY = np.meshgrid(np.linspace(0, 1.5, 400), np.linspace(0, 2.6, 400))   #fine grid for the nullclines

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True, layout="constrained")
    for ax, b in zip(axes, [0.25, 0.301, 0.85]):
        params = {**PARAMS, "beta": b}
        #Direction field
        draw_direction_field(ax, dupont, params, np.linspace(0, 1.5, 19), np.linspace(0, 2.6, 19))
        #Nullclines
        dZ, dY = dupont(0, [ZZ, YY], params)
        ax.contour(ZZ, YY, dZ, levels=[0], colors=[d_purple], linewidths=2)
        ax.contour(ZZ, YY, dY, levels=[0], colors=[d_orange], linewidths=2)
        #Trajectory from the unstimulated rest state
        sol = simulate(dupont, rest, (0, 20), params, t_eval=t)
        ax.plot(sol.y[0], sol.y[1], color=d_red, lw=1.2, label="trajectory")
        #Equilibrium 
        eq, eigs, tr, det = stability(params)
        stable = np.all(eigs.real < 0)
        ax.plot(*eq, "o", ms=8, color=d_green, mfc=d_green if stable else "white", mew=2,
                label="stable equilibrium" if stable else "unstable equilibrium")
        print(f"beta = {b}: equilibrium {np.round(eq, 3)}, eigenvalues {np.round(eigs, 2)}")
        ax.set(title=rf"$\beta = {b}$", xlabel="cytosolic Ca$^{2+}$, Z (µM)", xlim=(0, 1.5), ylim=(0, 2.6))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    #Legend entries for the nullclines
    axes[0].plot([], [], color=d_purple, lw=2, label=r"$\dot Z = 0$")
    axes[0].plot([], [], color=d_orange, lw=2, label=r"$\dot Y = 0$")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel("store Ca$^{2+}$, Y (µM)")
    render_figure(fig, "fig_phaseplane")

#Bifurcation diagram section
def bifurcation_figure(scan_betas, scan10):
    #Equilibrium branch, Z* is exact for every beta, Y* from equilibrium()
    #At each point, the largest real part of the Jacobian eigenvalues 
    beta_values = np.linspace(0.0, 1.0, 1001)
    Z_star, max_real = [], []
    for b in beta_values:
        eq, eigs, tr, det = stability({**PARAMS, "beta": b})
        Z_star.append(eq[0])
        max_real.append(eigs.real.max())
    Z_star, max_real = np.array(Z_star), np.array(max_real)
    stable_eq = max_real < 0

    #Hopf points 
    hopf_betas = beta_values[np.nonzero(np.diff(stable_eq))[0] + 1]
    print("equilibrium changes stability at beta ≈", np.round(hopf_betas, 3))

    #one full cycle of the beta = 0.5 simulation
    times = np.linspace(0, 60, 60001)
    late = times >= 40
    sol = simulate(dupont, equilibrium({**PARAMS, "beta": 0.0}), (0, 60), {**PARAMS, "beta": 0.5}, t_eval=times)
    t_kept = times[late]
    peaks, _ = find_peaks(sol.y[0, late], prominence=0.5)
    one_cycle = slice(peaks[0], peaks[1] + 1)
    seed_orbit = sol.y[:, late][:, one_cycle]
    seed_times = t_kept[one_cycle] - t_kept[peaks[0]]

    #Follow the cycle 
    orbit_betas, orbit_max, orbit_min, orbit_period = [], [], [], []
    for values in [np.linspace(0.5, 0.2895, 120), np.linspace(0.5, hopf_betas[1] - 0.001, 60)]:
        branch = continue_periodic_orbit(dupont, seed_orbit, seed_times, "beta", PARAMS, parameter_values=values)
        ok = branch.converged
        orbit_betas.append(values[ok])
        orbit_max.append(branch.maxima[ok, 0])
        orbit_min.append(branch.minima[ok, 0])
        orbit_period.append(branch.periods[ok])
        print("every orbit found:", branch.converged.all(), "  every orbit stable:", branch.stable.all())
    orbit_betas, orbit_max, orbit_min, orbit_period = map(np.concatenate, (orbit_betas, orbit_max, orbit_min, orbit_period))

    fig, (ax, ax_T) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")

    #Equilibrium, and the lowest and highest Z on each cycle
    ax.plot(np.where(stable_eq, beta_values, np.nan), Z_star, color=d_purple, label="stable equilibrium")
    ax.plot(np.where(~stable_eq, beta_values, np.nan), Z_star, "--", color=d_purple, label="unstable equilibrium")
    ax.plot(orbit_betas, orbit_max, "o", ms=3, color=d_orange, label="limit cycle (max and min of Z)")
    ax.plot(orbit_betas, orbit_min, "o", ms=3, color=d_orange)
    #Brute-force scan from the time-series section
    firing = ~np.isnan(scan10[2])
    ax.plot(scan_betas[firing], scan10[1][firing], "x", ms=4, color="black", label="brute-force scan")
    ax.plot(scan_betas[firing], scan10[0][firing], "x", ms=4, color="black")
    ax.set(xlabel=r"$\beta$", ylabel="cytosolic Ca$^{2+}$, Z (µM)", title="Bifurcation diagram")
    fig.legend(loc="outside lower center", ncol=4, frameon=False, fontsize=8)

    #The period of the oscillations changes with beta
    ax_T.plot(orbit_betas, orbit_period, "o", ms=3, color=d_green)
    ax_T.set(xlabel=r"$\beta$", ylabel="period (s)", title="Period of the limit cycle")

    for a in (ax, ax_T):
        for bh in hopf_betas:
            a.axvline(bh, color="grey", ls=":")      #Hopf points found from the eigenvalues
    render_figure(fig, "fig_bifurcation")

if __name__ == "__main__":
    print("rhs at (0.5, 1.0):", dupont(0, [0.5, 1.0], PARAMS))
    eq, eigs, tr, det = stability(PARAMS)
    print("equilibrium (Z*, Y*):", eq)
    print("eigenvalues:", eigs)
    print("rest state with no stimulus (beta = 0):", equilibrium({**PARAMS, "beta": 0.0}))
    scan_betas, scan10 = timeseries_figures()
    phaseplane_figures()
    bifurcation_figure(scan_betas, scan10)