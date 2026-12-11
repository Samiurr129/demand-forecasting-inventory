"""Animate the service-level trade-off from real simulation runs.

Each frame reruns the inventory simulation at a different target service
level, mirroring what the Streamlit slider does. Output:
assets/demo-service-level.gif
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import run_forecasts, run_inventory

ROOT = Path(__file__).resolve().parents[1]
r = run_forecasts()
services = [0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 0.995]
runs = [run_inventory(r, service_level=s) for s in services]
test = r["test"]

fig, ax = plt.subplots(figsize=(9, 4.6))
def draw(i):
    ax.clear()
    inv = runs[i]
    ax.plot(test.index, inv["fixed"]["levels"], color="#8A94A6", lw=1.6,
            label="Fixed reorder point")
    ax.plot(test.index, inv["forecast"]["levels"], color="#1F8A8A", lw=2,
            label="Forecast-driven")
    ax.set_title(
        f"Target service level {services[i]*100:.1f}%  |  "
        f"forecast policy cost £{inv['forecast']['total_cost']:,.0f}, "
        f"fill rate {inv['forecast']['fill_rate_pct']:.1f}%")
    ax.set_ylabel("Units on hand")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

ani = animation.FuncAnimation(fig, draw, frames=len(services), interval=900)
out = ROOT / "assets" / "demo-service-level.gif"
out.parent.mkdir(exist_ok=True)
ani.save(out, writer=animation.PillowWriter(fps=1.2))
print(f"wrote {out}")
