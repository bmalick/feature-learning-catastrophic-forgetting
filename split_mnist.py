import jax.numpy as jnp
import matplotlib.pyplot as plt

from cl import load_mnist_data, split_mnist, run

(X_train, y_train), (X_eval, y_eval) = load_mnist_data()

tasks_labels = [[0,1], [2,3], [4,5], [6,7], [8,9]]
num_tasks = len(tasks_labels)
mnist_split_train_data = split_mnist(X_train, y_train, tasks_labels)
mnist_split_eval_data = split_mnist(X_eval, y_eval, tasks_labels)

nstats = 3
epochs_per_task = 10
batch_size = 64
lr = 1e-3
beta1=0.9
beta2=0.999
xi = 1e-3
cvals = [0, 1]

fname = f'split_mnist_nstats={nstats}_epochs={epochs_per_task}_bs={batch_size}_lr={lr:.4f}_beta_1={beta1:.3f}_beta_2={beta2:.3f}_xi={xi:.3f}_cvals={cvals}'

results = run(
    nstats=nstats, cvals=cvals, tasks_labels=tasks_labels,
    train_data=mnist_split_train_data,
    eval_data=mnist_split_eval_data,
    batch_size=batch_size,
    lr=lr, epochs_per_task=epochs_per_task,
    beta1=beta1, beta2=beta2, xi=xi
)
fig, axes = plt.subplots(1, num_tasks, figsize=(7, 2), sharey=True)
if num_tasks == 1:
    axes = [axes]

t = jnp.arange(num_tasks) + 1

for j in range(num_tasks):
    for cval_, eval_matrix in results['mean'].items():
        axes[j].plot(t, eval_matrix[:, j], marker='s', label=f'cval={cval_}')
    axes[j].set_xticks(t)
    name = tuple(tasks_labels[j])
    axes[j].set_title(f'Task {j+1} {name}', fontsize=10)
    axes[j].set_xlabel('Tasks', fontsize=10)
    axes[j].axhline(0.5, c='k', ls=':', alpha=0.6, label='Chance' if j == 0 else "")
    if j == 0:
        axes[j].set_ylabel('Accuracy', fontsize=10)
    axes[j].grid(True, alpha=0.3)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=len(results['mean']) + 1)
fig.tight_layout()

for ext in ['png', 'pdf']:
    fig.savefig(f'{fname}.{ext}', bbox_inches='tight')
plt.close()
