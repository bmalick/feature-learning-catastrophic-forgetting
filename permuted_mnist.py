import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from argparse import ArgumentParser

from cl import load_mnist_data, permuted_mnist, run_permuted_data, extract_features, fit_and_eval_linear_probe, compute_acc

parser = ArgumentParser()
parser.add_argument('--num-tasks', '-n', type=int, default=5)
parser.add_argument('--epochs', '-e', type=int, default=20)
parser.add_argument('--batch_size', '-b', type=int, default=256)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--beta2', type=float, default=0.999)
parser.add_argument('--xi', type=float, default=0.1)
parser.add_argument('--cvals', '-', type=float, nargs='+', default=[0.1])
parser.add_argument('--reset-optim', action='store_true', default=False)
parser.add_argument('--hidden_dim', type=float, default=2000)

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

fname = f'permuted_mnist_hidden_dim={hidden_dim}_epochs={epochs_per_task}_bs={batch_size}_lr={lr:.5f}_beta_2={beta1:.3f}_beta_2={beta2:.3f}_xi={xi:.3f}_cvals={cvals}'

(X_train, y_train), (X_eval, y_eval) = load_mnist_data()
train_data, eval_data = permuted_mnist()

results, checkpoints = run_permuted_data(hidden_dim=hidden_dim,
    cvals=cvals,
    train_data=train_data, eval_data=eval_data,
    batch_size=batch_size,
    lr=lr, epochs_per_task=epochs_per_task,
    beta1=beta1, beta2=beta2, xi=xi,
    reset_optimizer=reset_optimizer
)

sorted_cvals = sorted(list(results.keys()))
n_tasks = len(train_data)
t = jnp.arange(n_tasks) + 1

fig, ax = plt.subplots(figsize=(4, 3))
for cval in sorted_cvals:
    res = []
    for i in range(len(results[cval])):
        res.append(results[cval][i][:i+1].mean())
    ax.plot(range(1,n_tasks+1), res, 'o-', label=f'c={cval}')
ax.set_xlabel('Number of tasks')
ax.set_ylabel('Fraction correct')
ax.axhline(results[sorted_cvals[-1]][0][0], ls='--', c='k')
ax.grid()
ax.legend()
fig.show()
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(f'{fname}.{ext}', bbox_inches='tight')
plt.close()


k = 0
x_probe_train_k, y_probe_train_k = train_data[k]
x_eval_k, y_eval_k = eval_data[k]

params_after_task_k = checkpoints[cval][k]
params_final = checkpoints[cval][-1]

# 1. Existing classifier (current model after all tasks)
existing_acc = float(compute_acc(params_final, x_eval_k, y_eval_k))

# 2. Fresh linear probe on current, frozen hidden features
current_feat_probe_acc = fit_and_eval_linear_probe(
    params_final, x_probe_train_k, y_probe_train_k, x_eval_k, y_eval_k, layer="h2"
)

# 3. Fresh linear probe on hidden features saved right after task `k` finished
saved_feat_probe_acc = fit_and_eval_linear_probe(
    params_after_task_k, x_probe_train_k, y_probe_train_k, x_eval_k, y_eval_k, layer="h2"
)
