"""
Reproduce Figure 4
average accuracy over all learned permuted-MNIST tasks as a function of the number of tasks.
"""
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from cl import load_mnist_data, make_permutations, run_permuted, run_joint

n_tasks = 10
nstats = 3
epochs_per_task = 20
batch_size = 256
lr = 1e-3
beta1 = 0.9
beta2 = 0.999
hidden_dim = 256        # paper: 2000
c_si = 0.1
xi = 0.1
dropout = 0.5
ewc_csv = 'ewc_kirkpatrick2017.csv'

fname = (f'permuted_mnist_ntasks={n_tasks}_nstats={nstats}_epochs={epochs_per_task}'
         f'_bs={batch_size}_lr={lr:.4f}_hidden={hidden_dim}_c={c_si}_xi={xi}_dropout={dropout}')

methods = {  # name: (c, dropout, colour)
    'SI': (c_si, 0.0, 'tab:blue'),
    'SGD': (0.0, 0.0, 'tab:green'),
    'SGD + dropout': (0.0, dropout, 'tab:red'),
}

(X_train, y_train), (X_test, y_test) = load_mnist_data()
perms = make_permutations(jax.random.PRNGKey(1234), n_tasks)
common = dict(epochs=epochs_per_task, batch_size=batch_size, lr=lr,
                beta1=beta1, beta2=beta2, hidden_dim=hidden_dim)

acc = {name: [] for name in methods}   # per seed: (n_tasks, n_tasks) test accuracy matrix
single_task_train_acc = []
joint_train_acc, joint_test_acc = [], []
t0 = time.time()
for seed in range(nstats):
    for name, (c, p_drop, _) in methods.items():
        a, first_tr = run_permuted(X_train, y_train, X_test, y_test, perms, seed,
                                    c=c, xi=xi, dropout=p_drop, **common)
        acc[name].append(np.asarray(a))
        if name == 'SI':
            single_task_train_acc.append(first_tr)
        print(f'[{time.time() - t0:7.0f}s] seed {seed} {name:14s} '
                f'final avg acc {np.mean(a[-1]):.4f}', flush=True)
    tr, te = run_joint(X_train, y_train, X_test, y_test, perms, seed, **common)
    joint_train_acc.append(tr)
    joint_test_acc.append(te)
    print(f'[{time.time() - t0:7.0f}s] seed {seed} joint          train {tr:.4f} test {te:.4f}', flush=True)

acc = {k: np.stack(v) for k, v in acc.items()}   # (nstats, n_tasks, n_tasks)
np.savez(f'{fname}.npz', perms=np.asarray(perms),
            single_task_train_acc=np.array(single_task_train_acc),
            joint_train_acc=np.array(joint_train_acc), joint_test_acc=np.array(joint_test_acc),
            **{f'acc_{k}': v for k, v in acc.items()})

# EWC curve replotted from Kirkpatrick et al. (2017)
ewc = None
with open(ewc_csv) as f:
    lines = [line.strip() for line in f if line.strip()]
header = ' '.join(line for line in lines if line.startswith('#'))
rows = [line.split(',') for line in lines if not line.startswith('#')]
cols = rows[0]   # column names: n_tasks,accuracy
vals = np.array(rows[1:], dtype=float)
ewc = {name: vals[:, i] for i, name in enumerate(cols)}
keep = ewc['n_tasks'] <= n_tasks
ewc = {name: v[keep] for name, v in ewc.items()}
ewc_label = 'EWC (PLACEHOLDER values)' if 'PLACEHOLDER' in header.upper() else 'EWC (Kirkpatrick et al.)'

# Average test accuracy over the tasks learned so far, after each task.
k = np.arange(1, n_tasks + 1)
lower = np.tril(np.ones((n_tasks, n_tasks)))
avg = {name: (a * lower).sum(-1) / k for name, a in acc.items()}   # (nstats, n_tasks)

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(3.6, 4.6), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 1.6]))
for ax in (ax_top, ax_bot):
    if ewc is not None:
        ax.plot(ewc['n_tasks'], ewc['accuracy'], color='gray', marker='o', ms=3, lw=1.5,
                label=ewc_label)
    for name, (_, _, colour) in methods.items():
        m, s = avg[name].mean(0), avg[name].std(0)
        ax.plot(k, m, color=colour, marker='o', ms=3, lw=1.5, label=name)
        ax.fill_between(k, m - s, m + s, color=colour, alpha=0.2, lw=0)
    ax.grid(True, alpha=0.3)

single = float(np.mean(single_task_train_acc))
joint = float(np.mean(joint_train_acc))
ax_top.axhline(single, color='k', ls=':', lw=1)
ax_top.annotate('', xy=(n_tasks + 0.15, joint), xytext=(n_tasks + 1.0, joint),
                arrowprops=dict(arrowstyle='-|>', color='k', lw=1.2),
                annotation_clip=False)

zoom_lo = min(avg['SI'].mean(0).min(), joint, single,
              ewc['accuracy'].min() if ewc is not None else 1.0) - 0.02
ax_top.set_ylim(zoom_lo, 1.0)
ax_bot.set_ylim(0.0, 1.0)
ax_bot.set_xlim(0.5, n_tasks + 0.5)
ax_bot.set_xticks(k)
ax_bot.set_xlabel('Number of tasks')
fig.supylabel('Average accuracy', fontsize=10)
handles, labels = ax_top.get_legend_handles_labels()
ax_bot.legend(handles, labels, fontsize=7, loc='lower left', frameon=False)
fig.tight_layout()

for ext in ['png', 'pdf']:
    fig.savefig(f'{fname}.{ext}', bbox_inches='tight')
plt.close()

print('\nFinal average test accuracy over all tasks (mean ± std over seeds):')
for name in methods:
    print(f'  {name:14s} {avg[name][:, -1].mean():.4f} ± {avg[name][:, -1].std():.4f}')
print(f'  {"joint":14s} {np.mean(joint_test_acc):.4f} ± {np.std(joint_test_acc):.4f}')
