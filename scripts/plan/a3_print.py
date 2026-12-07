import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

title = 'Repro Quantized Sliding (300 Width) Run 2'

'''
a3_list = {
    "admitted": [],
    "complete": [],
    "bcost": [],
    "cost": [],
    "var": [],
    "mean": [],
    "gamma": [],
    "var_aa": [],
    "mean_aa": [],
    "gamma_aa": [],
    "action": [],
    "stale": [],
    "kl": []
}
'''

data_path = Path(__file__).with_name("a3_list.json")
with data_path.open("r") as f:
    a3_list = json.load(f)

arrays = {
    name: np.asarray(a3_list[name], dtype=float)
    for name in (
        "action",
        "bcost",
        "cost",
        "var",
        "mean",
        "gamma",
        "stale",
        "kl",
    )
}
arrays["vars average"] = arrays.pop("var")
arrays["means average"] = arrays.pop("mean")
arrays["action"] = [np.mean(a) for a in arrays["action"]]
arrays["action average"] = arrays.pop("action")
x = np.array(a3_list["complete"])

fig, axes = plt.subplots(4, 2, figsize=(14, 16), sharex=True)
fig.suptitle(title + ' ENV 1 (Seed 42)', x=0.5, y=0.98, ha="center", va="top")
axes = axes.ravel()

for ax, (name, values) in zip(axes, arrays.items()):
    ax.plot(x, values, label=name)
    ax.set_title(name)
    ax.set_ylabel(name)
    ax.grid(alpha=0.25)

window_size = 100
kernel = np.ones(window_size) / window_size
action_smooth = np.convolve(arrays["action average"], kernel, mode='same')
action_ax = axes[list(arrays).index("action average")]
action_ax.plot(x, action_smooth, label=f"action average ({window_size}-step smooth)")
action_ax.legend()

cost = arrays["cost"]
cost_mask = np.isfinite(x) & np.isfinite(cost)
cost_m, cost_b = np.polyfit(x[cost_mask], cost[cost_mask], 1)
cost_ax = axes[list(arrays).index("cost")]
cost_ax.plot(x[cost_mask], cost_m * x[cost_mask] + cost_b,
             linestyle="--", linewidth=2, label=f"LOBF: {cost_m:.2f}x + {cost_b:.2f}")
cost_ax.legend()

axes[-2].set_xlabel("complete")
axes[-1].set_xlabel("complete")
fig.tight_layout()
plt.savefig("plots.png", dpi=300, bbox_inches="tight")
plt.show()

