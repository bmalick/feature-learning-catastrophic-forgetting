import jax.numpy as jnp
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
parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
parser.add_argument('--reset-optim', action='store_true', default=False)
parser.add_argument('--hidden_dim', type=int, default=256)
parser.add_argument('--save-dir', type=str, default='runs/permuted_joint')
args = parser.parse_args()

train_data, eval_data = permuted_mnist(args.num_tasks)
joint_train_data = [(
    jnp.concatenate([x for x, _ in train_data]),
    jnp.concatenate([y for _, y in train_data]),
)]
joint_eval_data = [(
    jnp.concatenate([x for x, _ in eval_data]),
    jnp.concatenate([y for _, y in eval_data]),
)]

run_permuted_data(hidden_dim=args.hidden_dim, cvals=[0.0], train_data=joint_train_data, eval_data=joint_eval_data,
    epochs_per_task=args.epochs, batch_size=args.batch_size, lr=args.lr, beta1=args.beta1, beta2=args.beta2, xi=args.xi,
    reset_optimizer=args.reset_optim, seeds=tuple(args.seeds), save_dir=args.save_dir)