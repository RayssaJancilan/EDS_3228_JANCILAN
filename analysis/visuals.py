"""Stage 6 (Visualize): static graphs and playable matplotlib animations."""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

from . import config  # noqa: E402

matplotlib.rcParams["animation.embed_limit"] = 60  # MB
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
VAR_TEXT = {c: f"{lab} ({unit})" for c, (lab, unit) in config.VARIABLES.items()}


def _save(fig, name):
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path.name


def plot_temp_vs_clock(frame, corr):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for g in config.GROUPS:
        part = frame[frame[config.GROUP_COLUMN] == g]
        pair = next(p for p in corr[g] if p["x"] == "temperature_c" and p["y"] == "clock_sm_mhz")
        r = "n/a" if pair["pearson"] is None else f"{pair['pearson']:.2f}"
        capped = part["power_cap_active"]
        ax.scatter(part.loc[capped, "temperature_c"], part.loc[capped, "clock_sm_mhz"], s=14, alpha=.6,
                   color=config.GROUP_COLORS[g], label=f"{config.GROUP_LABELS[g]}, power cap active (r = {r}, n = {len(part)})")
        if (~capped).any():
            ax.scatter(part.loc[~capped, "temperature_c"], part.loc[~capped, "clock_sm_mhz"], s=30, marker="x",
                       color=config.GROUP_COLORS[g], label=f"{config.GROUP_LABELS[g]}, power cap not active")
    ax.set_xlabel(VAR_TEXT["temperature_c"]); ax.set_ylabel(VAR_TEXT["clock_sm_mhz"])
    ax.set_title("SM clock versus GPU temperature (GPU 0, load phase)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False)
    return _save(fig, "fig1_temperature_vs_clock_scatter.png")


def plot_boxplots(frame):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.8))
    for ax, col in zip(axes, ["temperature_c", "clock_sm_mhz", "power_w"]):
        data = [frame.loc[frame[config.GROUP_COLUMN] == g, col] for g in config.GROUPS]
        bp = ax.boxplot(data, patch_artist=True, widths=.55, flierprops={"markersize": 3})
        for patch, g in zip(bp["boxes"], config.GROUPS):
            patch.set_facecolor(config.GROUP_COLORS[g]); patch.set_alpha(.55)
        ax.set_xticks(range(1, len(config.GROUPS) + 1))
        ax.set_xticklabels([f"{g}\n(n = {len(d)})" for g, d in zip(config.GROUPS, data)])
        ax.set_ylabel(VAR_TEXT[col])
    fig.suptitle("Distribution by workload (box = IQR, whiskers = 1.5 x IQR)", y=1.02)
    fig.tight_layout()
    return _save(fig, "fig2_group_boxplots.png")


def plot_time_series(frame):
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7), sharex=True)
    styles = {1: "-", 2: "--", 3: ":"}
    for ax, col in zip(axes, ["temperature_c", "clock_sm_mhz", "power_w"]):
        for (g, rep), part in frame.groupby([config.GROUP_COLUMN, "repeat"]):
            ax.plot(part["elapsed_s"], part[col], styles.get(int(rep), "-"), lw=1.2,
                    color=config.GROUP_COLORS[g], label=f"{g}, repeat {int(rep)}")
        ax.set_ylabel(VAR_TEXT[col])
    axes[-1].set_xlabel("Elapsed time since workload start (s)")
    axes[0].legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.suptitle("Temperature, SM clock and power during each run", y=1.02)
    fig.tight_layout()
    return _save(fig, "fig3_run_time_series.png")


def plot_correlation_heatmap(matrices):
    fig, axes = plt.subplots(1, len(config.GROUPS), figsize=(9, 4))
    for ax, g in zip(np.atleast_1d(axes), config.GROUPS):
        m = np.array([[np.nan if v is None else v for v in row] for row in matrices[g]["matrix"]], float)
        im = ax.imshow(m, vmin=-1, vmax=1, cmap="RdBu_r")
        names = [c.split("_")[0] if c != "utilization_gpu_pct" else "util" for c in matrices[g]["variables"]]
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.grid(False)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, "n/a" if np.isnan(m[i, j]) else f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if (not np.isnan(m[i, j]) and abs(m[i, j]) > 0.6) else "black")
        ax.set_title(f"{g}")
        if ax is not np.atleast_1d(axes)[0]:
            ax.set_yticklabels([])
    fig.colorbar(im, ax=axes, shrink=.8, label="Pearson r (n/a = constant variable)")
    return _save(fig, "fig4_correlation_heatmap.png")


def _grid(frame, step):
    """Common 1-D time grid and the per-group mean of linearly interpolated runs."""
    stop = min(part["elapsed_s"].max() for _, part in frame.groupby("run_id"))
    start = config.SUBSET_FILTER["min_elapsed_s"]
    grid = np.arange(start, np.floor(stop) + 1e-9, step)
    curves = {}
    for g in config.GROUPS:
        per_run = []
        for _, part in frame[frame[config.GROUP_COLUMN] == g].groupby("run_id"):
            per_run.append({c: np.interp(grid, part["elapsed_s"], part[c]) for c in ("temperature_c", "clock_sm_mhz")})
        curves[g] = {c: np.mean([r[c] for r in per_run], axis=0) for c in ("temperature_c", "clock_sm_mhz")}
        curves[g]["runs"] = len(per_run)
    return grid, curves


def _to_html(anim, path, fps):
    html = anim.to_jshtml(fps=fps, default_mode="loop")
    # Make the file self-contained: drop the Font Awesome CDN link and use text icons.
    html = re.sub(r'<link[^>]*font-awesome[^>]*>', "", html)
    html = html.replace('<i class="fa fa-play fa-flip-horizontal"></i>', "&#9664; Reverse")
    html = html.replace('<i class="fa fa-minus"></i>', "Slower")
    html = html.replace('<i class="fa fa-plus"></i>', "Faster")
    html = html.replace('<i class="fa fa-play"></i>', "Play &#9654;")
    html = html.replace('<i class="fa fa-pause"></i>', "Pause &#10074;&#10074;")
    html = re.sub(r'<i class="fa [^"]*"></i>', "", html)
    config.ANIMATION_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path.name


def animate_time_series(frame):
    """Animation 1: time-series reveal. Frame variable = elapsed time (s)."""
    grid, curves = _grid(frame, config.ANIMATION_STEP_S["series"])
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, dpi=70)
    lines = {}
    for ax, col in zip(axes, ["temperature_c", "clock_sm_mhz"]):
        allv = np.concatenate([curves[g][col] for g in config.GROUPS])
        pad = (allv.max() - allv.min()) * .08 or 1
        ax.set_xlim(grid[0], grid[-1]); ax.set_ylim(allv.min() - pad, allv.max() + pad)
        ax.set_ylabel(VAR_TEXT[col])
        for g in config.GROUPS:
            (lines[(g, col)],) = ax.plot([], [], lw=2, color=config.GROUP_COLORS[g],
                                         label=f"{g} (mean of {curves[g]['runs']} runs)")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[-1].set_xlabel("Elapsed time since workload start (s)")
    title = fig.suptitle("")

    def update(i):
        for (g, col), line in lines.items():
            line.set_data(grid[: i + 1], curves[g][col][: i + 1])
        title.set_text(f"Frame variable: elapsed time = {grid[i]:.0f} s (axes fixed across frames)")
        return list(lines.values())

    anim = animation.FuncAnimation(fig, update, frames=len(grid), blit=False)
    name = _to_html(anim, config.ANIMATION_DIR / "anim1_time_series_reveal.html", fps=6)
    plt.close(fig)
    return name, len(grid)


def animate_cumulative_scatter(frame):
    """Animation 2: cumulative temperature-clock scatter. Frame variable = elapsed time (s)."""
    start = config.SUBSET_FILTER["min_elapsed_s"]
    stop = min(part["elapsed_s"].max() for _, part in frame.groupby("run_id"))
    marks = np.arange(start, np.floor(stop) + 1e-9, config.ANIMATION_STEP_S["scatter"])
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=70)
    tx, cy = frame["temperature_c"], frame["clock_sm_mhz"]
    ax.set_xlim(tx.min() - 1, tx.max() + 1); ax.set_ylim(cy.min() - 50, cy.max() + 50)
    ax.set_xlabel(VAR_TEXT["temperature_c"]); ax.set_ylabel(VAR_TEXT["clock_sm_mhz"])
    scatters = {g: ax.scatter([], [], s=16, alpha=.6, color=config.GROUP_COLORS[g], label=config.GROUP_LABELS[g])
                for g in config.GROUPS}
    ax.legend(fontsize=8, loc="best")
    title = ax.set_title("")

    def update(i):
        shown = frame[frame["elapsed_s"] <= marks[i]]
        for g, sc in scatters.items():
            part = shown[shown[config.GROUP_COLUMN] == g]
            sc.set_offsets(np.column_stack([part["temperature_c"], part["clock_sm_mhz"]]) if len(part) else np.empty((0, 2)))
        title.set_text(f"Samples up to elapsed time {marks[i]:.0f} s (cumulative, n = {len(shown)})")
        return list(scatters.values())

    anim = animation.FuncAnimation(fig, update, frames=len(marks), blit=False)
    name = _to_html(anim, config.ANIMATION_DIR / "anim2_cumulative_scatter.html", fps=4)
    plt.close(fig)
    return name, len(marks)
