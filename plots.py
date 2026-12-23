import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from cl import load_history_csv, load_run_manifest


def plot_split_runs(run_dirs, show_std=False, num_tasks=5):
    tasks_labels = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]

    loaded = []
    for d in run_dirs:
        run_dir = Path(d)
        meta = load_run_manifest(run_dir)
        mean_arr, std_arr = load_history_csv(meta["csv_file"], folder=run_dir, has_std=True)
        loaded.append((float(meta["cval"]), np.asarray(mean_arr), np.asarray(std_arr), meta["fname"], run_dir))

    loaded.sort(key=lambda item: item[0])
    n_tasks = min(num_tasks, loaded[0][1].shape[0])
    eval_tasks = np.arange(loaded[0][1].shape[1]) + 1

    fig, axes = plt.subplots(1, n_tasks, figsize=(7, 2), sharey=True)
    if n_tasks == 1:
        axes = [axes]

    for j in range(n_tasks):
        for cval, eval_matrix, std_matrix, _, _ in loaded:
            y = eval_matrix[j, :]
            lines = axes[j].plot(eval_tasks, y, marker="s", label=f"cval={cval}")
            if show_std:
                color = lines[0].get_color()
                std_y = std_matrix[j, :]
                axes[j].fill_between(eval_tasks, y - std_y, y + std_y, color=color, alpha=0.2)
        axes[j].set_xticks(eval_tasks)
        axes[j].set_title(f"After Task {j + 1}", fontsize=10)
        axes[j].set_xlabel("Evaluated Task", fontsize=10)
        axes[j].axhline(0.5, c="k", ls=":", alpha=0.6, label="Chance" if j == 0 else "")
        if j == 0:
            axes[j].set_ylabel("Accuracy", fontsize=10)
        axes[j].grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=len(loaded) + 1)
    fig.tight_layout()

    cvals_str = [cval if cval % 1 else int(cval) for cval, *_ in loaded]
    out_fname = f"{loaded[0][3].split('_cval=')[0]}_cvals={cvals_str}"

    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_fname}.{ext}", bbox_inches="tight")
    plt.close()


def plot_permuted_all(run_dirs, joint_dir=None, out_prefix="permuted_mnist", num_tasks=5):
    loaded = []
    for d in run_dirs:
        run_dir = Path(d)
        meta = load_run_manifest(run_dir)
        mean_arr, std_arr = load_history_csv(meta["csv_file"], folder=run_dir, has_std=True)

        probes_rel = meta.get("probes_file", "probes.json")
        probes_path = run_dir / probes_rel
        probes = json.loads(probes_path.read_text(encoding="utf-8")) if probes_path.exists() else None

        corrs = {layer: np.asarray(load_history_csv(rel_path, folder=run_dir, has_std=False))
            for layer, rel_path in meta.get("omegas", {}).items()}
        loaded.append((float(meta["cval"]), np.asarray(mean_arr), np.asarray(std_arr), probes, corrs))

    loaded.sort(key=lambda item: item[0])
    n_tasks = loaded[0][1].shape[0]
    tasks_x = np.arange(1, n_tasks + 1)

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for cval, mat, std_mat, _, _ in loaded:
        curve = np.array([mat[i, : i + 1].mean() for i in range(n_tasks)])
        curve_std = np.array([std_mat[i, : i + 1].mean() for i in range(n_tasks)])
        lines = ax.plot(tasks_x, curve, "o-", label=f"c={cval}")
        ax.fill_between(tasks_x, curve - curve_std, curve + curve_std, color=lines[0].get_color(), alpha=0.15)

    if joint_dir is not None:
        j_dir = Path(joint_dir)
        j_meta = load_run_manifest(j_dir)
        j_mean, _ = load_history_csv(j_meta["csv_file"], folder=j_dir, has_std=True)
        joint_acc = float(np.asarray(j_mean)[0, 0])
        ax.axhline(joint_acc, ls="--", c="k", label=f"joint ({joint_acc:.4f})")

    ax.set_xticks(tasks_x)
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_prefix}_acc.{ext}", bbox_inches="tight")
    plt.close()

    valid_probes = [(cval, p) for cval, _, _, p, _ in loaded if p is not None]
    if valid_probes:
        layers = list(valid_probes[0][1]["layers"].keys())
        k = valid_probes[0][1]["probe_task"]
        task_label = f"Task {k + 1}"
        fig, axes = plt.subplots(len(valid_probes), len(layers), figsize=(4.6 * len(layers), 3.2 * len(valid_probes)), sharex=True, sharey=True, squeeze=False)
        for row, (cval, p) in enumerate(valid_probes):
            x_steps = np.array(p["task_indices"]) + 1
            for col, layer in enumerate(layers):
                ax = axes[row, col]
                lp = p["layers"][layer]
                ax.axhline(lp["saved_ref"], ls="--", c="k", alpha=0.75, label=f"Probe on saved features ({task_label})")
                ax.plot(x_steps, p["existing_accs"], "s-", label=f"Current head ({task_label})")
                ax.plot(x_steps, lp["current_probe"], "o-", label=f"Probe on current features")
                if row == 0:
                    ax.set_title(f"Layer {layer}")
                if row == len(valid_probes) - 1:
                    ax.set_xlabel("Tasks trained")
                if col == 0:
                    ax.set_ylabel(f"c={cval}\nAccuracy")
                ax.set_xticks(x_steps)
                ax.set_ylim(0.0, 1.02)
                ax.grid(True, alpha=0.3)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, fontsize=10, frameon=True, framealpha=0.95)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
        for ext in ["png", "pdf"]:
            fig.savefig(f"{out_prefix}_probes_task={k+1}.{ext}", bbox_inches="tight")
        plt.close()

    corr_layers = [("w1", "First layer weights"), ("w2", "Second layer weights")]
    if all(all(layer in corrs for layer, _ in corr_layers) for _, _, _, _, corrs in loaded):
        fig, axes = plt.subplots(len(loaded), len(corr_layers), figsize=(2.5 * len(corr_layers) + 1, 2.5 * len(loaded)), squeeze=False)
        im = None
        for row, (cval, _, _, _, corrs) in enumerate(loaded):
            for col, (layer, title) in enumerate(corr_layers):
                ax = axes[row, col]
                corr = corrs[layer]
                im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, extent=(0.5, n_tasks + 0.5, n_tasks + 0.5, 0.5))
                ax.set_xticks(range(1, n_tasks + 1))
                ax.set_yticks(range(1, n_tasks + 1))
                if row == 0:
                    ax.set_title(title)
                if row == len(loaded) - 1:
                    ax.set_xlabel("Task")
                if col == 0:
                    ax.set_ylabel(f"c={cval}\nTask")
        if im is not None:
            fig.colorbar(im, ax=axes, ticks=[-1, 0, 1], shrink=0.8)
        for ext in ["png", "pdf"]:
            fig.savefig(f"{out_prefix}_omega_corr.{ext}", bbox_inches="tight")
        plt.close()


def plot_joint_permuted(run_dir, num_tasks=5, out_prefix=None):
    run_dir = Path(run_dir)
    meta = load_run_manifest(run_dir)
    mean_arr, std_arr = load_history_csv(meta["csv_file"], folder=run_dir, has_std=True)

    joint_acc = float(np.asarray(mean_arr)[0, 0])
    joint_std = float(np.asarray(std_arr)[0, 0])

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.axhline(joint_acc, ls="--", c="k", label=f"joint ({joint_acc:.4f})")
    ax.set_xlim(1, num_tasks)
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Fraction correct")
    ax.grid()
    ax.legend()
    fig.tight_layout()

    prefix = Path(out_prefix) if out_prefix else run_dir / f"joint_{meta['fname']}"
    for ext in ["png", "pdf"]:
        fig.savefig(f"{prefix}.{ext}", bbox_inches="tight")
    plt.close()

    return joint_acc, joint_std


def plot_similarity_extension(run_dirs, out_prefix="similarity_ext"):
    records = []
    for d in run_dirs:
        run_dir = Path(d)
        meta = load_run_manifest(run_dir)
        s_path = run_dir / meta.get("similarity_summary_file", "similarity_summary.json")
        if s_path.exists():
            records.append(json.loads(s_path.read_text(encoding="utf-8")))

    cvals = sorted({r["cval"] for r in records})
    fracs = sorted({r["perm_fraction"] for r in records})
    by_key = {(r["cval"], r["perm_fraction"]): r for r in records}
    layers = ("h1", "h2")
    x = np.arange(len(fracs))

    def series(cval, *path):
        values = []
        for f in fracs:
            v = by_key[(cval, f)]
            for key in path:
                v = v[key]
            values.append(100 * v)
        return np.array(values)

    fig, axes = plt.subplots(len(cvals), len(layers), figsize=(8, 2.6 * len(cvals) + 0.8), sharex=True, sharey=True, squeeze=False)
    lowest = 100.0

    for row, cval in enumerate(cvals):
        head = series(cval, "t1_head_after_t2_mean")
        for col, layer in enumerate(layers):
            ax = axes[row, col]
            probe = series(cval, "probes", layer, "after_t2_mean")
            saved = series(cval, "probes", layer, "saved_mean")
            ax.plot(x, head, "s-", color="C0", label="Current head")
            ax.plot(x, saved, "D--", color="black", mfc="none", ms=7, label="Probe on saved features")
            ax.plot(x, probe, "o-", color="C1", label="Probe on current features")
            lowest = min(lowest, head.min(), probe.min(), saved.min())
        name = "no SI" if cval == 0 else "SI"
        axes[row, 0].set_ylabel(f"c={cval:g} ({name})\nAccuracy (%)")

    for col, layer in enumerate(layers):
        axes[0, col].set_title(f"Task 1, layer {layer}")
        axes[-1, col].set_xlabel("Pixels permuted in Task 2")

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{f:.0%}" for f in fracs])
        ax.set_xlim(-0.3, len(fracs) - 0.7)
        ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylim(np.floor(lowest - 4), 102)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_prefix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)



if __name__ == "__main__":
    split_runs = [
        "runs/split/split_mnist_cval=0_hidden_dim=256_seeds=[42, 43, 44]_epochs=10_bs=64_lr=0.0010_beta_1=0.900_beta_2=0.999_xi=0.001",
        "runs/split/split_mnist_cval=1_hidden_dim=256_seeds=[42, 43, 44]_epochs=10_bs=64_lr=0.0010_beta_1=0.900_beta_2=0.999_xi=0.001",
    ]
    plot_split_runs(split_runs, show_std=True, num_tasks=5)

    permuted_runs = [
        "runs/permuted/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.0",
        "runs/permuted/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.1",
    ]
    joint_dir = (
        "runs/permuted_joint/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.0"
    )
    plot_permuted_all(permuted_runs, joint_dir=joint_dir, num_tasks=5)

    joint_acc, _ = plot_joint_permuted(joint_dir, num_tasks=5)

    frac_sim_runs = [
        'runs/similarity_task/frac=0.10/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.0', 
        'runs/similarity_task/frac=0.10/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.1',
        # 'runs/similarity_task/frac=0.10/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=1.0',
        'runs/similarity_task/frac=0.50/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.0',
        'runs/similarity_task/frac=0.50/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.1',
        # 'runs/similarity_task/frac=0.50/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=1.0',
        'runs/similarity_task/frac=1.00/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.0',
        'runs/similarity_task/frac=1.00/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=0.1',
        # 'runs/similarity_task/frac=1.00/permuted_mnist_hidden_dim=256_epochs=20_bs=256_lr=0.00100_beta_1=0.900_beta_2=0.999_xi=0.100_cval=1.0'
    ]
    plot_similarity_extension(frac_sim_runs)