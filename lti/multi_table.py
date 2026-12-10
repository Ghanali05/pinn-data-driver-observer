"""multi_table.py -- Table 'multi-trajectory training' of Chapter 4: RMSE x2 and the windowed |e2| of NN1 on its own K = 6 training
trajectories, for the saved networks net_nc400_<seed>.pt and net_nc150_<seed>.pt (data regenerated with the generator of multi_exp.py)."""
import json, numpy as np, torch
from System4 import A, B, C, D_w, n, p, P0, R0, simulate_true
from Network4 import PINNObserver
torch.set_num_threads(1)
K, T_END, NOISE = 6, 20.0, 0.05
def rows(tag, NC):
    out = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed); win = []; rm2 = []
        net = PINNObserver(n, p, P0, R0, t_end=T_END, hidden_x=32, layers_x=3); net.load_state_dict(torch.load(f"net_{tag}_{seed}.pt")); net.eval()
        for k in range(K):
            x0 = np.array([2.0, -1.0]) + rng.normal(0, 1.2, 2); xh0 = x0 + rng.normal(0, 0.6, 2)
            t, x, y, u = simulate_true(x0=x0, t_end=T_END)
            rng.uniform(0, T_END, NC); rng.standard_normal(NC)                  # same stream as multi_exp.py
            with torch.no_grad(): xh = net.x_hat(torch.tensor(t.reshape(-1, 1), dtype=torch.float32), torch.tensor(np.tile(xh0, (len(t), 1)), dtype=torch.float32)).numpy()
            e2 = np.abs(x[1] - xh[:, 1]); rm2.append(np.sqrt((e2 ** 2).mean())); win.append([e2[t <= 2].mean(), e2[(t > 2) & (t <= 8)].mean(), e2[t > 8].mean()])
        out.append((np.mean(rm2), np.mean(win, axis=0)))
    return out
for tag, NC in (("nc400", 400), ("nc150", 150)):
    r = rows(tag, NC); rm = [a for a, _ in r]; w = np.array([b for _, b in r])
    print(f"{tag}: seeds 0,1,2   RMSE x2 per seed {np.round(rm, 3).tolist()} mean {np.mean(rm):.3f}   |e2| 0-2s {w[:,0].min():.2f}-{w[:,0].max():.2f}   >8s {w[:,2].min():.3f}-{w[:,2].max():.3f}")
for l in open("results_multi.jsonl"):
    d = json.loads(l); print("  jsonl", d["tag"], d["seed"], "rmse2", round(d["rmse2"], 3))
