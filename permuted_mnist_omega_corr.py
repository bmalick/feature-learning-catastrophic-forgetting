import numpy as np
import matplotlib.pyplot as plt
from argparse import ArgumentParser

from cl import permuted_mnist, run_permuted_data

parser = ArgumentParser()
parser.add_argument('--num-tasks', '-n', type=int, default=5)
parser.add_argument('--epochs', '-e', type=int, default=20)
parser.add_argument('--batch_size', '-b', type=int, default=256)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--beta2', type=float, default=0.999)
parser.add_argument('--xi', type=float, default=0.1)
parser.add_argument('--cvals', '-', type=float, nargs='+', default=[0.0, 0.1])
parser.add_argument('--reset-optim', action='store_true', default=False)
parser.add_argument('--hidden_dim', type=int, default=256)

args = parser.parse_args([])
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

fname = f'permuted_mnist_omega_corr_n={num_tasks}_hidden_dim={hidden_dim}_epochs={epochs_per_task}_bs={batch_size}_lr={lr:.5f}_beta_1={beta1:.3f}_beta_2={beta2:.3f}_xi={xi:.3f}_cvals={cvals}'

train_data, eval_data = permuted_mnist(num_tasks)

results, omegas = run_permuted_data(hidden_dim=hidden_dim,
    cvals=cvals,
    train_data=train_data, eval_data=eval_data,
    batch_size=batch_size,
    lr=lr, epochs_per_task=epochs_per_task,
    beta1=beta1, beta2=beta2, xi=xi,
    reset_optimizer=reset_optimizer,
    return_omegas=True
)

sorted_cvals = sorted(list(results.keys()))
n_tasks = len(train_data)

# Figure 5: correlation matrices of the per-task weight importances omega^mu
layers = [('w1', 'First layer weights'), ('w2', 'Second layer weights')]
fig, axes = plt.subplots(len(sorted_cvals), len(layers),
                         figsize=(2.5 * len(layers) + 1, 2.5 * len(sorted_cvals)),
                         squeeze=False)
for row, cval in enumerate(sorted_cvals):
    for col, (k, title) in enumerate(layers):
        W = np.stack([np.asarray(omegas[cval][mu][k]).ravel() for mu in range(n_tasks)])
        corr = np.corrcoef(W)
        ax = axes[row, col]
        im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1,
                       extent=(0.5, n_tasks + 0.5, n_tasks + 0.5, 0.5))
        ax.set_xticks(range(1, n_tasks + 1))
        ax.set_yticks(range(1, n_tasks + 1))
        if row == 0:
            ax.set_title(title)
        if row == len(sorted_cvals) - 1:
            ax.set_xlabel('Task')
        if col == 0:
            ax.set_ylabel(f'c={cval}\nTask')
fig.colorbar(im, ax=axes, ticks=[-1, 0, 1], shrink=0.8)
for ext in ['png', 'pdf']:
    fig.savefig(f'{fname}.{ext}', bbox_inches='tight')
plt.close()
