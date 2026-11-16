import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from argparse import ArgumentParser

from cl import load_mnist_data, split_mnist, run_split_data

parser = ArgumentParser()
parser.add_argument('--nstats', type=int, default=3)
parser.add_argument('--num-tasks', '-n', type=int, default=5)
parser.add_argument('--epochs', '-e', type=int, default=10)
parser.add_argument('--batch_size', '-b', type=int, default=64)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--beta2', type=float, default=0.999)
parser.add_argument('--xi', type=float, default=1e-3)
parser.add_argument('--cvals', '-', type=float, nargs='+', default=[0, 1])
parser.add_argument('--reset-optim', type=bool, action='store_true', default=True)
parser.add_argument('--hidden_dim', type=float, default=256)

args = parser.parse_args([])
nstats = args.nstats
num_tasks = args.num_tasks
epochs_per_task = args.epochs
batch_size = args.batch_size
lr = args.lr
beta1 = args.beta1
beta2 = args.beta2
xi = args.xi
cvals = args.cvals
reset_optimizer = args.reset_optim
hidden_dim = args.hidden_dim

fname = f'split_mnist_hidden_dim={hidden_dim}_nstats={nstats}_epochs={epochs_per_task}_bs={batch_size}_lr={lr:.4f}_beta_1={beta1:.3f}_beta_2={beta2:.3f}_xi={xi:.3f}_cvals={cvals}'

tasks_labels = [[0,1], [2,3], [4,5], [6,7], [8,9]]
(X_train, y_train), (X_eval, y_eval) = load_mnist_data()
num_tasks = len(tasks_labels)
mnist_split_train_data = split_mnist(X_train, y_train, tasks_labels)
mnist_split_eval_data = split_mnist(X_eval, y_eval, tasks_labels)

results = run_split_data(hidden_dim=hidden_dim,
    nstats=nstats, cvals=cvals, tasks_labels=tasks_labels,
    train_data=mnist_split_train_data,
    eval_data=mnist_split_eval_data,
    batch_size=batch_size,
    lr=lr, epochs_per_task=epochs_per_task,
    beta1=beta1, beta2=beta2, xi=xi,
    reset_optimizer=reset_optimizer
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
