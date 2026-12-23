from argparse import ArgumentParser
import json
from pathlib import Path
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from cl import compute_acc, fit_and_eval_linear_probe, load_history_csv, load_run_manifest, load_mnist_data, run_permuted_data, save_run_manifest, to_categorical

def make_similarity_permuted_mnist(frac, seed=42):
    (X_tr, y_tr), (X_ev, y_ev) = load_mnist_data()
    n_classes = int(jnp.max(y_tr)) + 1
    n_pixels = X_tr.shape[1]
    n_perm = int(round(np.clip(frac, 0.0, 1.0) * n_pixels))

    rng = np.random.default_rng(seed)
    perm0 = np.arange(n_pixels)
    perm1 = perm0.copy()
    if n_perm > 1:
        chosen = np.sort(rng.choice(n_pixels, size=n_perm, replace=False))
        perm1[chosen] = rng.permutation(chosen)
    y_tr_oh = to_categorical(y_tr, n_classes)
    y_ev_oh = to_categorical(y_ev, n_classes)
    train_data = [
        (X_tr[:, jnp.array(perm0)], y_tr_oh),
        (X_tr[:, jnp.array(perm1)], y_tr_oh)]
    eval_data = [
        (X_ev[:, jnp.array(perm0)], y_ev_oh),
        (X_ev[:, jnp.array(perm1)], y_ev_oh)]
    return train_data, eval_data


def load_ckpt(run_dir, cval, seed, task_idx):
    p = Path(run_dir) / f"checkpoints/cval={cval}_seed={seed}_task={task_idx}.npz"
    if not p.exists():
        p = Path(run_dir) / f"checkpoints/cval={int(cval)}_seed={seed}_task={task_idx}.npz"
    with np.load(p) as d:
        return {k: jnp.asarray(d[k]) for k in d.files}


def run_similarity_sweep(fractions, cvals, seeds, epochs, batch_size,
    lr, beta1, beta2, xi, hidden_dim, save_dir="runs/similarity_task"):
    out_root = Path(save_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dirs = []

    for frac in fractions:
        train_data, eval_data = make_similarity_permuted_mnist(frac, seed=42)
        x_tr1, y_tr1 = train_data[0]
        x_ev1, y_ev1 = eval_data[0]
        x_ev2, y_ev2 = eval_data[1]

        sub_dir = out_root / f"frac={frac:.2f}"
        run_permuted_data(hidden_dim=hidden_dim, cvals=cvals, train_data=train_data, eval_data=eval_data,
            epochs_per_task=epochs, batch_size=batch_size,
            lr=lr, beta1=beta1, beta2=beta2, xi=xi,
            reset_optimizer=False, seeds=seeds, save_dir=str(sub_dir))

        for cval in cvals:
            fname = (
                f"permuted_mnist_hidden_dim={hidden_dim}_epochs={epochs}"
                f"_bs={batch_size}_lr={lr:.5f}_beta_1={beta1:.3f}_beta_2={beta2:.3f}"
                f"_xi={xi:.3f}_cval={cval}"
            )
            run_dir = sub_dir / fname
            meta = load_run_manifest(run_dir)
            mean_mat, _ = load_history_csv(meta["csv_file"], folder=run_dir, has_std=True)
            mean_mat = np.asarray(mean_mat)

            t1_head_after_t2 = []
            t2_acc_after_t2 = []
            probes_by_seed = {"h1": {"saved": [], "after_t2": []}, "h2": {"saved": [], "after_t2": []}}

            for s in seeds:
                ckpt_t1 = load_ckpt(run_dir, cval, s, 0)
                ckpt_t2 = load_ckpt(run_dir, cval, s, 1)
                t1_head_after_t2.append(float(compute_acc(ckpt_t2, x_ev1, y_ev1)))
                t2_acc_after_t2.append(float(compute_acc(ckpt_t2, x_ev2, y_ev2)))
                for layer in ("h1", "h2"):
                    probes_by_seed[layer]["saved"].append(fit_and_eval_linear_probe(ckpt_t1, x_tr1, y_tr1, x_ev1, y_ev1, layer=layer))
                    probes_by_seed[layer]["after_t2"].append(fit_and_eval_linear_probe(ckpt_t2, x_tr1, y_tr1, x_ev1, y_ev1, layer=layer))

            summary = {
                "perm_fraction": float(frac),
                "cval": float(cval),
                "t1_acc_after_t1_mean": float(mean_mat[0, 0]),
                "t1_head_after_t2_mean": float(np.mean(t1_head_after_t2)),
                "t1_head_after_t2_std": float(np.std(t1_head_after_t2)),
                "t2_acc_after_t2_mean": float(np.mean(t2_acc_after_t2)),
                "t2_acc_after_t2_std": float(np.std(t2_acc_after_t2)),
                "forgetting_t1": float(mean_mat[0, 0] - mean_mat[1, 0]),
                "probes": {
                    layer: {
                        "saved_mean": float(np.mean(vals["saved"])),
                        "after_t2_mean": float(np.mean(vals["after_t2"])),
                        "after_t2_std": float(np.std(vals["after_t2"])),
                    }
                    for layer, vals in probes_by_seed.items()
                },
            }
            (run_dir / "similarity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            meta["similarity_summary_file"] = "similarity_summary.json"
            save_run_manifest(run_dir, meta)
            run_dirs.append(str(run_dir))
    return run_dirs


parser = ArgumentParser()
parser.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.5, 1.0])
parser.add_argument("--cvals", type=float, nargs="+", default=[0.0, 0.1, 1.0])
parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
parser.add_argument("--epochs", "-e", type=int, default=20)
parser.add_argument("--batch-size", "-b", type=int, default=256)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--beta1", type=float, default=0.9)
parser.add_argument("--beta2", type=float, default=0.999)
parser.add_argument("--xi", type=float, default=0.1)
parser.add_argument("--hidden-dim", type=int, default=256)
parser.add_argument("--save-dir", type=str, default="runs/similarity_task")
args = parser.parse_args()

run_similarity_sweep(fractions=tuple(args.fractions), cvals=tuple(args.cvals), seeds=tuple(args.seeds),
    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, beta1=args.beta1, beta2=args.beta2,
    xi=args.xi, hidden_dim=args.hidden_dim, save_dir=args.save_dir)