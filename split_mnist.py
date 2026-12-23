from argparse import ArgumentParser

from cl import load_mnist_data, split_mnist, run_split_data

parser = ArgumentParser()
parser.add_argument('--nstats', type=int, default=3)
parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
parser.add_argument('--num-tasks', '-n', type=int, default=5)
parser.add_argument('--epochs', '-e', type=int, default=10)
parser.add_argument('--batch_size', '-b', type=int, default=64)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--beta2', type=float, default=0.999)
parser.add_argument('--xi', type=float, default=1e-3)
parser.add_argument('--cvals', '-', type=float, nargs='+', default=[0, 1])
parser.add_argument('--reset-optim', action='store_true', default=True)
parser.add_argument('--hidden_dim', type=int, default=256)
parser.add_argument('--save-dir', type=str, default='runs/split')
args = parser.parse_args()

tasks_labels = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]][: args.num_tasks]
(X_train, y_train), (X_eval, y_eval) = load_mnist_data()
mnist_split_train_data = split_mnist(X_train, y_train, tasks_labels)
mnist_split_eval_data = split_mnist(X_eval, y_eval, tasks_labels)

run_split_data(hidden_dim=args.hidden_dim, seeds=tuple(args.seeds), cvals=args.cvals, tasks_labels=tasks_labels,
    train_data=mnist_split_train_data, eval_data=mnist_split_eval_data, batch_size=args.batch_size,
    epochs_per_task=args.epochs, lr=lr, beta1=args.beta1, beta2=args.beta2, xi=args.xi,
    reset_optimizer=args.reset_optim, save_dir=args.save_dir)