import jax.numpy as jnp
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
parser.add_argument('--reset-optim', action='store_true', default=False)
parser.add_argument('--hidden_dim', type=int, default=256)

args = parser.parse_args([])
num_tasks = args.num_tasks
epochs = args.epochs
batch_size = args.batch_size
lr = args.lr
beta1 = args.beta1
beta2 = args.beta2
xi = args.xi
reset_optimizer = args.reset_optim
hidden_dim = args.hidden_dim

fname = f'joint_permuted_mnist_n={num_tasks}_hidden_dim={hidden_dim}_epochs={epochs}_bs={batch_size}_lr={lr:.5f}_beta_1={beta1:.3f}_beta_2={beta2:.3f}'

train_data, eval_data = permuted_mnist(num_tasks)

# Joint training: concatenate every permuted task into a single "task".
# With only one task there is nothing to consolidate, so c=0 (plain training).
joint_train_data = [(jnp.concatenate([x for x, _ in train_data]),
                     jnp.concatenate([y for _, y in train_data]))]
joint_eval_data = [(jnp.concatenate([x for x, _ in eval_data]),
                    jnp.concatenate([y for _, y in eval_data]))]

results = run_permuted_data(hidden_dim=hidden_dim,
    cvals=[0.0],
    train_data=joint_train_data, eval_data=joint_eval_data,
    batch_size=batch_size,
    lr=lr, epochs_per_task=epochs,
    beta1=beta1, beta2=beta2, xi=xi,
    reset_optimizer=reset_optimizer
)

# Every task has the same number of eval examples, so accuracy on the
# concatenated eval set equals the mean accuracy over the tasks.
joint_acc = float(results[0.0][0][0])
print(f'Joint training accuracy over {num_tasks} tasks: {joint_acc:.4f}')

fig, ax = plt.subplots(figsize=(4, 3))
ax.axhline(joint_acc, ls='--', c='k', label=f'joint ({joint_acc:.4f})')
ax.set_xlim(1, num_tasks)
ax.set_xlabel('Number of tasks')
ax.set_ylabel('Fraction correct')
ax.grid()
ax.legend()
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(f'{fname}.{ext}', bbox_inches='tight')
plt.close()
