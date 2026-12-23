import json
import numpy as np
import jax.numpy as jnp
from pathlib import Path
from argparse import ArgumentParser

from cl import compute_acc, fit_and_eval_linear_probe, load_run_manifest, permuted_mnist, run_permuted_data, save_run_manifest

parser = ArgumentParser()
parser.add_argument('--num-tasks', '-n', type=int, default=5)
parser.add_argument('--epochs', '-e', type=int, default=20)
parser.add_argument('--batch_size', '-b', type=int, default=256)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--beta2', type=float, default=0.999)
parser.add_argument('--xi', type=float, default=0.1)
parser.add_argument('--cvals', type=float, nargs='+', default=[0.0, 0.1])
parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
parser.add_argument('--reset-optim', action='store_true', default=False)
parser.add_argument('--hidden_dim', type=int, default=256)
parser.add_argument('--save-dir', type=str, default='runs/permuted')
args = parser.parse_args()

train_data, eval_data = permuted_mnist(args.num_tasks)

run_permuted_data(hidden_dim=args.hidden_dim, cvals=args.cvals, train_data=train_data, eval_data=eval_data,
    epochs_per_task=args.epochs, batch_size=args.batch_size, lr=args.lr, beta1=args.beta1, beta2=args.beta2,
    xi=args.xi, reset_optimizer=args.reset_optim, seeds=tuple(args.seeds), save_dir=args.save_dir)

k = 0
x_tr, y_tr = train_data[k]
x_ev, y_ev = eval_data[k]
task_indices = list(range(k, args.num_tasks))

for cval in args.cvals:
    fname = (
        f"permuted_mnist_hidden_dim={args.hidden_dim}_epochs={args.epochs}"
        f"_bs={args.batch_size}_lr={args.lr:.5f}_beta_1={args.beta1:.3f}_beta_2={args.beta2:.3f}"
        f"_xi={args.xi:.3f}_cval={cval}"
    )
    run_dir = Path(args.save_dir) / fname
    meta = load_run_manifest(run_dir)
    seed0 = meta["seeds"][0]

    def load_ckpt(t_idx):
        p = run_dir / f"checkpoints/cval={cval}_seed={seed0}_task={t_idx}.npz"
        if not p.exists():
            p = run_dir / f"checkpoints/cval={int(cval)}_seed={seed0}_task={t_idx}.npz"
        with np.load(p) as d:
            return {key: jnp.asarray(d[key]) for key in d.files}

    ckpt_k = load_ckpt(k)
    existing_accs = [float(compute_acc(load_ckpt(t_idx), x_ev, y_ev)) for t_idx in task_indices]

    layers_payload = {}
    for layer in ("h1", "h2"):
        saved_ref = float(fit_and_eval_linear_probe(ckpt_k, x_tr, y_tr, x_ev, y_ev, layer=layer))
        current_probe = [float(fit_and_eval_linear_probe(load_ckpt(t_idx), x_tr, y_tr, x_ev, y_ev, layer=layer))
            for t_idx in task_indices]
        layers_payload[layer] = {"saved_ref": saved_ref, "current_probe": current_probe}

    probe_payload = {"probe_task": k, "seed": seed0, "task_indices": task_indices,
        "existing_accs": existing_accs, "layers": layers_payload}

    with (run_dir / "probes.json").open("w", encoding="utf-8") as f:
        json.dump(probe_payload, f, indent=2)

    meta["probes_file"] = "probes.json"
    save_run_manifest(run_dir, meta)