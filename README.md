# Feature learning and catastrophic forgetting

**Objective**: Investigate whether forgetting reflects changes in learned features, changes in the classifier, or both.

**Core implementation**: Implement a small MLP, ordinary sequential training, and Synaptic Intelligence from scratch in JAX. Include joint training on all tasks as a reference.

**Data**: Use five Permuted-MNIST tasks, each with a fixed pixel permutation and the same ten digit labels.

**Required reproduction**: After training each task, evaluate every task encountered so far. Reproduce a reduced version of the paper's continual-learning comparison, measuring final average accuracy, forgetting on earlier tasks, and performance on the newest task.

**Investigation beyond the paper**: Save the network after every task. For an earlier task, compare:
- The existing classifier's accuracy.
- A newly fitted linear classifier using the current, frozen hidden features.
- A linear classifier using the hidden features saved immediately after that earlier task was learned.

Use the same probe-training and held-out evaluation examples throughout. These diagnostic probes must not update the continual learner.

This comparison investigates whether useful features remain available but are poorly used by the current output layer, or whether they have become less useful to a linear classifier. A decrease in probe accuracy does not prove that all information has disappeared.

**Controlled extension**: In a two-task experiment, vary task similarity by permuting a small, medium, or large fraction of pixels. Investigate whether Synaptic Intelligence preserves useful features more effectively for similar tasks and whether stronger preservation hinders learning the second task.

**Required output**: The implementation, task-by-task accuracy matrix, forgetting curves, layerwise probe results, and an evidence-based explanation of what the network retains.

**Scope**: A two-hidden-layer MLP, five tasks, three seeds, and one extension are sufficient. A small replay-buffer comparison is optional.

**Compute**: CPU feasible with a fixed MNIST subset; GPU helpful for repeated runs.

**Reference**: Zenke, Poole, and Ganguli, [Continual Learning Through Synaptic Intelligence](https://proceedings.mlr.press/v70/zenke17a.html), ICML 2017.

Reference implementation: [Authors' repository](https://github.com/ganguli-lab/pathint).
