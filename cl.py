import jax
import json
import numpy as np
import jax.numpy as jnp
from tqdm import tqdm
from pathlib import Path
from sklearn.datasets import fetch_openml

# data
def load_mnist_data():
    mnist = fetch_openml('mnist_784', version=1, parser='auto')
    X = mnist.data.to_numpy().reshape(-1, 28*28) / 255.
    y = mnist.target.to_numpy().astype(int)
    return (jnp.array(X[:60000]), jnp.array(y[:60000])), (jnp.array(X[60000:]), jnp.array(y[60000:]))

def to_categorical(y, n_classes):
    N = y.shape[0]
    out = jnp.zeros((N, n_classes))
    out = out.at[jnp.arange(N), y].set(1.)
    return out

def split_mnist(X: jnp.array, y: jnp.array, labels):
    n_classes = len(jnp.unique(y))
    out = []
    for ls in labels:
        idx = jnp.where(jnp.isin(y, jnp.array(ls)))[0]
        out.append((X[idx], to_categorical(y[idx], n_classes)))
    return out

def permuted_mnist(num_tasks: int = 5):
    (X_tr, y_tr), (X_ev, y_ev) = load_mnist_data()
    n_classes = len(jnp.unique(y_tr))
    permutations = []
    main_key = jax.random.PRNGKey(42)
    for i in range(num_tasks):
        perm_key, main_key = jax.random.split(main_key)
        idx = jnp.arange(X_tr.shape[1])
        if i>0:
            idx = jax.random.permutation(perm_key, idx)
        permutations.append(idx)

    out = []
    for (X, y) in ((X_tr, y_tr), (X_ev, y_ev)):
        data = []
        for perm in permutations:
            data.append((X[:, perm], to_categorical(y, n_classes)))
        out.append(data)

    return out


# save runs
def save_run_manifest(run_dir, payload):
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    with (run_path / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

def load_run_manifest(run_dir):
    with (Path(run_dir) / "manifest.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def save_history_csv(path, arr, folder=None, std=None):
    out_dir = Path(folder) if folder else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    file_path = out_dir / Path(path)

    arr = np.asarray(arr)
    if std is not None:
        std = np.asarray(std)
        data = np.column_stack([arr.ravel(), std.ravel()])
        header = f"shape={arr.shape},mean,std"
    else:
        data = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        header = f"shape={arr.shape}"

    np.savetxt(file_path, data, delimiter=",", header=header, comments="")
    return file_path


def load_history_csv(path, folder=None, has_std=False):
    in_dir = Path(folder) if folder else Path(".")
    file_path = in_dir / Path(path)

    with file_path.open("r", encoding="utf-8") as f:
        header = f.readline().strip()

    shape_part = header.split("shape=", 1)[1]
    shape_str = shape_part.split(",mean", 1)[0] if ",mean" in shape_part else shape_part
    shape = tuple(int(x) for x in shape_str.strip("()").split(",") if x.strip())

    data = np.loadtxt(file_path, delimiter=",", skiprows=1)
    if has_std:
        data = np.atleast_2d(data)
        return data[:, 0].reshape(shape), data[:, 1].reshape(shape)
    return np.asarray(data).reshape(shape)


# model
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



# training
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

@jax.jit
def train_step(params, m, v, t, x_b, y_b, Omega_mu, theta_tilde, c_val, task_classes, lr, beta1, beta2, xi):
    ce_loss_fn = lambda p: task_cross_entropy_loss(p, x_b, y_b, task_classes)
    ce_loss, ce_grads = jax.value_and_grad(ce_loss_fn)(params)
    loss, grads = jax.value_and_grad(lambda p: custom_loss_fn(p, x_b, y_b, Omega_mu, theta_tilde, c_val, task_classes))(params)
    new_params, new_m, new_v = adam_step(params, grads, m, v, t, lr=lr, beta1=beta1, beta2=beta2)
    return new_params, new_m, new_v, ce_grads, loss


# runs
def run_split_data(hidden_dim, cvals, train_data, eval_data, tasks_labels, epochs_per_task, batch_size,
        lr, beta1, beta2, xi, nstats, reset_optimizer, seeds=(42, 43, 44), save_dir="runs/split"):
    acc_mean = {}
    acc_std = {}
    n_tasks = len(tasks_labels)
    run_seeds = list(seeds)
    out_dir = Path(save_dir)
    for cval in cvals:
        runs = []
        for run_idx, seed in enumerate(run_seeds):
            seed_key = jax.random.PRNGKey(seed)
            params = init_params(seed_key, hidden_dim=hidden_dim)
            run_key = seed_key

            adam_m, adam_v = init_adam_state(params)
            t = 1

            omega_history = []
            delta_history = []
            evals = []

            for mu in tqdm(range(n_tasks), desc=f'c={cval}, seed={seed} ({run_idx}/{len(run_seeds)})'):
                if mu>0 and reset_optimizer:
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
                        params, adam_m, adam_v, ce_grads, loss = train_step(params, adam_m, adam_v, t, x_batch, y_batch, Omega_mu, theta_tilde, cval, tasks_labels[mu], lr, beta1, beta2, xi)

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
        fname = (
            f"split_mnist_cval={cval}_hidden_dim={hidden_dim}_seeds={run_seeds}"
            f"_epochs={epochs_per_task}_bs={batch_size}_lr={lr:.4f}"
            f"_beta_1={beta1:.3f}_beta_2={beta2:.3f}_xi={xi:.3f}"
        )
        run_dir = out_dir / fname 
        save_history_csv(f"{fname}.csv", acc_mean[cval], folder=str(run_dir), std=acc_std[cval])
        save_run_manifest(run_dir, {
            "mode": "split",
            "fname": fname,
            "cval": float(cval),
            "seeds": list(run_seeds),
            "csv_file": f"{fname}.csv",
        })
    history = dict(mean=acc_mean, std=acc_std)
    return history


def run_permuted_data(hidden_dim, cvals, train_data, eval_data, epochs_per_task, batch_size, lr, beta1, beta2, xi, reset_optimizer=False, return_omegas=False,
    seeds=(42, 43, 44),
    save_dir="runs/permuted",
    ):
    n_tasks = len(train_data)
    tasks_labels = jnp.arange(train_data[0][1].shape[1])
    out_dir = Path(save_dir)

    all_evals = {}
    all_evals_std = {}
    all_omegas = {}

    checkpoints = {cval: [] for cval in cvals}

    for cval in cvals:
        fname = (
            f'permuted_mnist_hidden_dim={hidden_dim}_epochs={epochs_per_task}'
            f'_bs={batch_size}_lr={lr:.5f}_beta_1={beta1:.3f}_beta_2={beta2:.3f}'
            f'_xi={xi:.3f}_cval={cval}'
        )
        run_dir = out_dir / fname
        omega_dir = run_dir / 'omegas'
        ckpt_dir = run_dir / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        seed_evals = []
        seed_omegas = []
        seed_checkpoints = []

        for seed in seeds:
            seed_key = jax.random.PRNGKey(seed)
            params = init_params(seed_key, hidden_dim=hidden_dim)
            run_key = seed_key
            adam_m, adam_v = init_adam_state(params)
            t = 1

            omega_history = []
            delta_history = []
            evals = []
            run_ckpts = []

            for mu in tqdm(range(n_tasks), desc=f"c={cval}, seed={seed}"):
                if mu>0 and reset_optimizer:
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

                for _ in range(epochs_per_task):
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
                        params, adam_m, adam_v, ce_grads, loss = train_step(
                            params, adam_m, adam_v, t, x_batch, y_batch, Omega_mu, theta_tilde, cval, tasks_labels, lr, beta1, beta2, xi)

                        for k in params.keys():
                            delta_theta = params[k] - prev_params[k]
                            task_omega_sum[k] += -ce_grads[k] * delta_theta
                        t += 1

                delta_mu = {k: params[k] - theta_tilde[k] for k in params.keys()}
                omega_nu = {k: jnp.maximum(0.0, task_omega_sum[k]) for k in params.keys()}

                omega_history.append(omega_nu)
                delta_history.append(delta_mu)

                ckpt_copy = {k: jnp.copy(v) for k, v in params.items()}
                run_ckpts.append(ckpt_copy)
                np.savez(
                    ckpt_dir / f"cval={cval}_seed={seed}_task={mu}.npz",
                    **{k: np.asarray(v) for k, v in ckpt_copy.items()},
                )

                task_accs = []
                for j in range(n_tasks):
                    x_eval, y_eval = eval_data[j]
                    acc = compute_acc(params, x_eval, y_eval)
                    task_accs.append(float(acc))
                evals.append(task_accs)
            seed_evals.append(evals)
            seed_omegas.append(omega_history)
            seed_checkpoints.append(run_ckpts)

        seed_evals = np.asarray(seed_evals)
        mean_eval = seed_evals.mean(axis=0)
        std_eval = seed_evals.std(axis=0)

        all_evals[cval] = jnp.array(mean_eval)
        all_evals_std[cval] = jnp.array(std_eval)
        all_omegas[cval] = seed_omegas[0]
        checkpoints[cval] = seed_checkpoints[-1]

        save_history_csv(
            f"{fname}.csv",
            mean_eval,
            folder=str(run_dir),
            std=std_eval,
        )
        omega_manifest = {}
        if n_tasks > 1:
            for layer in ("w1", "w2"):
                W = np.stack([np.asarray(seed_omegas[0][mu][layer]).ravel() for mu in range(n_tasks)])
                corr = np.corrcoef(W)
                save_history_csv(
                    f"corr_{layer}_seed={seeds[0]}.csv",
                    corr,
                    folder=str(omega_dir),
                )
                omega_manifest[layer] = f"omegas/corr_{layer}_seed={seeds[0]}.csv"

        save_run_manifest(run_dir, {
            "mode": "permuted",
            "fname": fname,
            "cval": float(cval),
            "seeds": list(seeds),
            "csv_file": f"{fname}.csv",
            "omegas": omega_manifest,
            "checkpoints": [
                f"checkpoints/cval={cval}_seed={s}_task={mu}.npz"
                for s in seeds for mu in range(n_tasks)
            ],
        })

    if return_omegas:
        return all_evals, all_omegas
    return all_evals, checkpoints

def extract_features(params, x, layer="h2"):
    if x.ndim == 1:
        x = x.reshape(1, -1)
    elif x.ndim > 2:
        x = x.reshape(x.shape[0], -1)

    h1 = jnp.maximum(0.0, jnp.dot(x, params["w1"]) + params["b1"])
    if layer == "h1":
        return h1

    h2 = jnp.maximum(0.0, jnp.dot(h1, params["w2"]) + params["b2"])
    if layer == "h2":
        return h2

    raise ValueError(f"Unknown layer '{layer}'. Use 'h1' or 'h2'")


def fit_and_eval_linear_probe(params_for_features, x_probe_train, y_probe_train, x_eval, y_eval, layer="h2", epochs=20, batch_size=256, lr=1e-2, seed=0):
    feat_train = jax.lax.stop_gradient(extract_features(params_for_features, x_probe_train, layer=layer))
    feat_eval = jax.lax.stop_gradient(extract_features(params_for_features, x_eval, layer=layer))

    feat_dim = feat_train.shape[1]
    n_classes = y_probe_train.shape[1]

    key = jax.random.PRNGKey(seed)
    probe_params = {
        "w": jnp.zeros((feat_dim, n_classes)),
        "b": jnp.zeros((n_classes,)),
    }
    m, v = init_adam_state(probe_params)

    def probe_loss(p, feats, y_oh):
        logits = jnp.dot(feats, p["w"]) + p["b"]
        shifted = logits - jnp.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - jnp.log(jnp.sum(jnp.exp(shifted), axis=-1, keepdims=True))
        return -jnp.sum(y_oh * log_probs) / feats.shape[0]

    @jax.jit
    def probe_step(p, m_state, v_state, step_idx, feats_b, y_b):
        _, grads = jax.value_and_grad(probe_loss)(p, feats_b, y_b)
        return adam_step(p, grads, m_state, v_state, step_idx, lr=lr)

    n_samples = feat_train.shape[0]
    n_batches = max(1, n_samples // batch_size)
    step = 1

    for _ in range(epochs):
        key, perm_key = jax.random.split(key)
        perm = jax.random.permutation(perm_key, n_samples)
        f_shuf = feat_train[perm]
        y_shuf = y_probe_train[perm]

        for b in range(n_batches):
            start = b * batch_size
            end = min(start + batch_size, n_samples)
            probe_params, m, v = probe_step(
                probe_params, m, v, step, f_shuf[start:end], y_shuf[start:end]
            )
            step += 1

    eval_logits = jnp.dot(feat_eval, probe_params["w"]) + probe_params["b"]
    preds = jnp.argmax(eval_logits, axis=-1)
    targets = jnp.argmax(y_eval, axis=-1)
    return float(jnp.mean(preds == targets))


