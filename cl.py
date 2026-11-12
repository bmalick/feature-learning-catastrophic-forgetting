import jax
import jax.numpy as jnp
from sklearn.datasets import fetch_openml


def load_mnist_data():
    # as_frame=False + liac-arff parser avoids importing pandas
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    X = mnist.data.reshape(-1, 28*28) / 255.
    y = mnist.target.astype(int)
    return (jnp.array(X[:60000]), jnp.array(y[:60000])), (jnp.array(X[60000:]), jnp.array(y[60000:]))

def to_categorical(y, n_classes):
    N = y.shape[0]
    out = jnp.zeros((N, n_classes))
    out = out.at[jnp.arange(N), y].set(1.)
    return out

def split_mnist(X, y, labels):
    n_classes = len(jnp.unique(y))
    out = []
    for ls in labels:
        idx = jnp.where(jnp.isin(y, jnp.array(ls)))[0]
        out.append((X[idx], to_categorical(y[idx], n_classes)))
    return out

def init_params(key, input_dim=784, hidden_dim=256, output_dim=10):
    k1, k2, k3 = jax.random.split(key, 3)
    params = {
        'w1': jax.random.normal(k1, (input_dim, hidden_dim)) * jnp.sqrt(2.0 / input_dim),
        'b1': jnp.zeros((hidden_dim,)),
        'w2': jax.random.normal(k2, (hidden_dim, hidden_dim)) * jnp.sqrt(2.0 / hidden_dim),
        'b2': jnp.zeros((hidden_dim,)),
        'w3': jnp.zeros((hidden_dim, output_dim)),
        'b3': jnp.zeros((output_dim,))
    }
    return params

def forward(params, x):
    if x.ndim == 1:
        x = x.reshape(1, -1)
    elif x.ndim > 2:
        x = x.reshape(x.shape[0], -1)
    h1 = jnp.maximum(0.0, jnp.dot(x, params['w1']) + params['b1'])
    h2 = jnp.maximum(0.0, jnp.dot(h1, params['w2']) + params['b2'])
    logits = jnp.dot(h2, params['w3']) + params['b3']
    return logits

def cross_entropy_loss(params, x, y_one_hot):
    logits = forward(params, x)
    max_logits = jnp.max(logits, axis=-1, keepdims=True)
    shifted_logits = logits - max_logits
    log_probs = shifted_logits - jnp.log(jnp.sum(jnp.exp(shifted_logits), axis=-1, keepdims=True))
    loss = -jnp.sum(y_one_hot * log_probs) / x.shape[0]
    return loss

def init_adam_state(params):
    m = {k: jnp.zeros_like(v) for k, v in params.items()}
    v = {k: jnp.zeros_like(v) for k, v in params.items()}
    return m, v

def adam_step(params, grads, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = {}
    new_m = {}
    new_v = {}
    for k in params.keys():
        new_m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
        new_v[k] = beta2 * v[k] + (1 - beta2) * (grads[k] ** 2)
        m_hat = new_m[k] / (1 - (beta1 ** t))
        v_hat = new_v[k] / (1 - (beta2 ** t))
        new_params[k] = params[k] - lr * m_hat / (jnp.sqrt(v_hat) + eps)
    return new_params, new_m, new_v

def task_cross_entropy_loss(params, x, y_one_hot, task_classes):
    logits = forward(params, x)
    task_logits = jnp.take(logits, jnp.array(task_classes), axis=-1)
    task_y = jnp.take(y_one_hot, jnp.array(task_classes), axis=-1)
    max_logits = jnp.max(task_logits, axis=-1, keepdims=True)
    shifted_logits = task_logits - max_logits
    log_probs = shifted_logits - jnp.log(jnp.sum(jnp.exp(shifted_logits), axis=-1, keepdims=True))
    loss = -jnp.sum(task_y * log_probs) / x.shape[0]
    return loss

def custom_loss_fn(params, x, y_one_hot, Omega_mu, theta_tilde, c, task_classes):
    ce_loss = task_cross_entropy_loss(params, x, y_one_hot, task_classes)
    reg_loss = sum(jnp.sum(Omega_mu[k] * (params[k] - theta_tilde[k]) ** 2) for k in params.keys())
    total_loss = jnp.where(c == 0.0, ce_loss, ce_loss + c * reg_loss)
    return total_loss

def compute_acc(params, x, y1h):
    logits = forward(params, x)
    preds = jnp.argmax(logits, axis=-1)
    true_labels = jnp.argmax(y1h, axis=-1)
    return jnp.mean(preds == true_labels)

def compute_task_acc(params, x, y_one_hot, task_classes):
    logits = forward(params, x)
    mask = jnp.array([i in task_classes for i in range(logits.shape[1])])
    masked_logits = jnp.where(mask, logits, -1e9)
    preds = jnp.argmax(masked_logits, axis=-1)
    true_labels = jnp.argmax(y_one_hot, axis=-1)
    return jnp.mean(preds == true_labels)

def run(cvals, train_data, eval_data, tasks_labels, epochs_per_task=5, batch_size=64, lr=1e-3, beta1=0.9, beta2=0.999, xi=1e-3, nstats=1, reset_optimizer=True):
    @jax.jit
    def train_step(params, m, v, t, x_b, y_b, Omega_mu, theta_tilde, c_val, task_classes):
        ce_loss_fn = lambda p: task_cross_entropy_loss(p, x_b, y_b, task_classes)
        ce_loss, ce_grads = jax.value_and_grad(ce_loss_fn)(params)
        loss, grads = jax.value_and_grad(lambda p: custom_loss_fn(p, x_b, y_b, Omega_mu, theta_tilde, c_val, task_classes))(params)
        new_params, new_m, new_v = adam_step(params, grads, m, v, t, lr=lr, beta1=beta1, beta2=beta2)
        return new_params, new_m, new_v, ce_grads, loss
    acc_mean = {}
    acc_std = {}
    n_tasks = len(tasks_labels)
    main_key = jax.random.PRNGKey(42)
    run_keys = []
    for _ in range(nstats):
        run_key, main_key = jax.random.split(main_key)
        run_keys.append(run_key)
    for cval in cvals:
        runs = []
        for run_idx in range(nstats):
            run_key = run_keys[run_idx]
            params = init_params(run_key)

            adam_m, adam_v = init_adam_state(params)
            t = 1

            omega_history = []
            delta_history = []
            evals = []

            for mu in range(n_tasks):
                if mu>0:
                    adam_m, adam_v = init_adam_state(params)
                    t = 1
                theta_tilde = {k: jnp.copy(v) for k, v in params.items()}
                task_omega_sum = {k: jnp.zeros_like(v) for k, v in params.items()}
                Omega_mu = {k: jnp.zeros_like(v) for k, v in params.items()}
                for k in params.keys():
                    past_omega_sum = 0.0
                    for nu_idx in range(mu):
                        past_omega_sum += omega_history[nu_idx][k] / (delta_history[nu_idx][k] ** 2 + xi)
                    Omega_mu[k] = past_omega_sum

                x_train, y_train = train_data[mu]
                num_samples = x_train.shape[0]
                num_batches = max(1, num_samples // batch_size)

                for epoch in range(epochs_per_task):
                    run_key, epoch_key = jax.random.split(run_key)
                    perm = jax.random.permutation(epoch_key, num_samples)
                    x_shuffled = x_train[perm]
                    y_shuffled = y_train[perm]

                    for b in range(num_batches):
                        start_idx = b * batch_size
                        end_idx = min(start_idx + batch_size, num_samples)
                        x_batch = x_shuffled[start_idx:end_idx]
                        y_batch = y_shuffled[start_idx:end_idx]

                        prev_params = {k: jnp.copy(p) for k, p in params.items()}
                        params, adam_m, adam_v, ce_grads, loss = train_step(params, adam_m, adam_v, t, x_batch, y_batch, Omega_mu, theta_tilde, cval, tasks_labels[mu])

                        for k in params.keys():
                            delta_theta = params[k] - prev_params[k]
                            task_omega_sum[k] += -ce_grads[k] * delta_theta
                        t += 1

                delta_mu = {k: params[k] - theta_tilde[k] for k in params.keys()}
                omega_nu = {k: jnp.maximum(0.0, task_omega_sum[k]) for k in params.keys()}

                omega_history.append(omega_nu)
                delta_history.append(delta_mu)

                task_accs = []
                for j in range(n_tasks):
                    x_eval, y_eval = eval_data[j]
                    acc = compute_task_acc(params, x_eval, y_eval, tasks_labels[j])
                    task_accs.append(float(acc))
                evals.append(task_accs)
            runs.append(evals)
        runs = jnp.array(runs)
        acc_mean[cval] = jnp.mean(runs, axis=0)
        acc_std[cval] = jnp.std(runs, axis=0)
    return dict(mean=acc_mean, std=acc_std)


# ---------------------------------------------------------------------------
# Permuted MNIST (single shared head, all 10 classes in every task)
# ---------------------------------------------------------------------------
from functools import partial


def make_permutations(key, n_tasks, n_pixels=784):
    """One fixed pixel permutation per task. Task 1 keeps the original image order."""
    perms = [jnp.arange(n_pixels)]
    for _ in range(n_tasks - 1):
        key, sub = jax.random.split(key)
        perms.append(jax.random.permutation(sub, n_pixels))
    return jnp.stack(perms)


def forward_train(params, x, key, dropout):
    """Forward pass with inverted dropout on both hidden layers (dropout is a static float)."""
    k1, k2 = jax.random.split(key)
    h1 = jnp.maximum(0.0, x @ params['w1'] + params['b1'])
    if dropout > 0:
        h1 = h1 * jax.random.bernoulli(k1, 1 - dropout, h1.shape) / (1 - dropout)
    h2 = jnp.maximum(0.0, h1 @ params['w2'] + params['b2'])
    if dropout > 0:
        h2 = h2 * jax.random.bernoulli(k2, 1 - dropout, h2.shape) / (1 - dropout)
    return h2 @ params['w3'] + params['b3']


def int_cross_entropy(logits, y):
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.take_along_axis(log_probs, y[:, None], axis=1))


def _gather_batch(X, y, perms, idx):
    """Global index i -> example i % n under the permutation of task i // n."""
    n = X.shape[0]
    ex, task = idx % n, idx // n
    xb = jnp.take_along_axis(X[ex], perms[task], axis=1)
    return xb, y[ex]


@partial(jax.jit, static_argnames=('batch_size', 'dropout'))
def train_epoch(state, X, y, perms, key, Omega, theta_tilde, c, lr, beta1, beta2,
                batch_size, dropout):
    """One epoch over the union of the tasks in `perms` (one task for sequential
    training, all tasks for joint training). Also accumulates the SI path
    integral omega = sum_t -g_ce(t) * delta_theta(t), using the unregularised
    loss gradient as in Zenke et al. (2017)."""
    n_total = X.shape[0] * perms.shape[0]
    n_batches = n_total // batch_size
    k_shuf, k_drop = jax.random.split(key)
    order = jax.random.permutation(k_shuf, n_total)[:n_batches * batch_size]
    order = order.reshape(n_batches, batch_size)
    drop_keys = jax.random.split(k_drop, n_batches)

    def step(carry, inp):
        params, m, v, t, omega_sum = carry
        bidx, dkey = inp
        xb, yb = _gather_batch(X, y, perms, bidx)
        g_ce = jax.grad(lambda p: int_cross_entropy(forward_train(p, xb, dkey, dropout), yb))(params)
        grads = {k: g_ce[k] + 2.0 * c * Omega[k] * (params[k] - theta_tilde[k]) for k in params}
        new_params, m, v = adam_step(params, grads, m, v, t, lr=lr, beta1=beta1, beta2=beta2)
        omega_sum = {k: omega_sum[k] - g_ce[k] * (new_params[k] - params[k]) for k in params}
        return (new_params, m, v, t + 1, omega_sum), None

    state, _ = jax.lax.scan(step, state, (order, drop_keys))
    return state


@jax.jit
def perm_accuracy(params, X, y, perm):
    preds = jnp.argmax(forward(params, X[:, perm]), axis=-1)
    return jnp.mean(preds == y)


def run_permuted(X_train, y_train, X_test, y_test, perms, seed, c=0.0, xi=0.1,
                 dropout=0.0, epochs=10, batch_size=256, lr=1e-3, beta1=0.9,
                 beta2=0.999, hidden_dim=256):
    """Sequential training on permuted-MNIST tasks, with SI when c > 0.

    Returns acc[i, j] = test accuracy on task j after training task i, and the
    training accuracy on task 1 right after it was learned."""
    n_tasks = perms.shape[0]
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = init_params(init_key, hidden_dim=hidden_dim)
    zeros = lambda: {k: jnp.zeros_like(p) for k, p in params.items()}
    Omega = zeros()
    acc = jnp.zeros((n_tasks, n_tasks))
    first_task_train_acc = None
    for mu in range(n_tasks):
        theta_tilde = {k: jnp.copy(p) for k, p in params.items()}
        m, v = init_adam_state(params)  # optimizer reset at each task
        state = (params, m, v, jnp.asarray(1.0), zeros())
        for _ in range(epochs):
            key, ek = jax.random.split(key)
            state = train_epoch(state, X_train, y_train, perms[mu:mu + 1], ek, Omega,
                                theta_tilde, c, lr, beta1, beta2, batch_size, dropout)
        params, omega_sum = state[0], state[4]
        # Consolidate: Omega += relu(omega) / (Delta^2 + xi)
        Omega = {k: Omega[k] + jnp.maximum(0.0, omega_sum[k])
                 / ((params[k] - theta_tilde[k]) ** 2 + xi) for k in params}
        for j in range(n_tasks):
            acc = acc.at[mu, j].set(perm_accuracy(params, X_test, y_test, perms[j]))
        if mu == 0:
            first_task_train_acc = float(perm_accuracy(params, X_train, y_train, perms[0]))
    return acc, first_task_train_acc


def run_joint(X_train, y_train, X_test, y_test, perms, seed, epochs=10, batch_size=256,
              lr=1e-3, beta1=0.9, beta2=0.999, hidden_dim=256):
    """Train on all tasks at once. Returns (mean train acc, mean test acc) over tasks."""
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = init_params(init_key, hidden_dim=hidden_dim)
    zeros = {k: jnp.zeros_like(p) for k, p in params.items()}
    m, v = init_adam_state(params)
    state = (params, m, v, jnp.asarray(1.0), zeros)
    for _ in range(epochs):
        key, ek = jax.random.split(key)
        state = train_epoch(state, X_train, y_train, perms, ek, zeros, zeros, 0.0,
                            lr, beta1, beta2, batch_size, 0.0)
    params = state[0]
    tr = jnp.mean(jnp.array([perm_accuracy(params, X_train, y_train, p) for p in perms]))
    te = jnp.mean(jnp.array([perm_accuracy(params, X_test, y_test, p) for p in perms]))
    return float(tr), float(te)
