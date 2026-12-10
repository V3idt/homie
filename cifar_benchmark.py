"""Small residual classifier used to test training proposals on CIFAR-10."""

import math
import os
import tarfile
from pathlib import Path

# Parallel runs each use a single BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


BATCH_SIZE = 128
UPDATES = 256
CHECKPOINTS = (64, 128, 256)
STEP_DECAY = (0.05, 0.05, 0.05, 0.05, 0.005, 0.005, 0.0005, 0.0005)
PILOT_SEEDS = (1421, 1422)
TEST_SEEDS = (1521, 1522, 1523)


def load_dataset(archive):
    training, test = [], None
    with tarfile.open(archive, mode="r|gz") as source:
        for member in source:
            name = Path(member.name).name
            if name == "test_batch.bin" or name in {f"data_batch_{i}.bin" for i in range(1, 6)}:
                with source.extractfile(member) as payload:
                    rows = np.frombuffer(payload.read(), np.uint8).reshape(-1, 3073)
                if name == "test_batch.bin":
                    test = rows
                else:
                    training.append(rows)
    if len(training) != 5 or test is None:
        raise ValueError("Expected the official CIFAR-10 binary archive")
    rng = np.random.default_rng(311)

    def balanced_indices(rows, count):
        return np.stack([
            rng.choice(np.flatnonzero(rows[:, 0] == label), count, replace=False)
            for label in range(10)
        ])

    def pool(rows):
        pixels = rows[:, 1:].reshape(-1, 3, 8, 4, 8, 4)
        features = pixels.mean(axis=(3, 5), dtype=np.float32).reshape(len(rows), 192) / 255
        return features, rows[:, 0]

    rows = np.concatenate(training)
    split = balanced_indices(rows, 1200)
    train_x, train_y = pool(rows[rng.permutation(split[:, :1000].flatten())])
    validation_x, validation_y = pool(rows[split[:, 1000:].flatten()])
    test_x, test_y = pool(test[balanced_indices(test, 400).flatten()])
    mean = train_x.mean(axis=0)
    scale = np.maximum(train_x.std(axis=0), np.float32(1e-6))
    return (
        ((train_x - mean) / scale, train_y),
        ((validation_x - mean) / scale, validation_y),
        ((test_x - mean) / scale, test_y),
    )


def initialize(rng):
    return [
        rng.standard_normal((192, 128), dtype=np.float32) * math.sqrt(2 / 192),
        np.zeros(128, np.float32),
        rng.standard_normal((128, 128), dtype=np.float32) * math.sqrt(2 / 128),
        np.zeros(128, np.float32),
        rng.standard_normal((128, 10), dtype=np.float32) * math.sqrt(1 / 128),
        np.zeros(10, np.float32),
    ]


def forward(inputs, parameters):
    w0, b0, w1, b1, w2, b2 = parameters
    hidden = np.maximum(inputs @ w0 + b0, 0)
    branch = np.maximum(hidden @ w1 + b1, 0)
    residual = hidden + np.float32(0.5) * branch
    return residual @ w2 + b2, (hidden, branch, residual)


def cross_entropy(logits, targets):
    shifted = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    totals = weights.sum(axis=1, keepdims=True)
    losses = np.log(totals[:, 0]) - (shifted * targets).sum(axis=1)
    return losses.mean(), weights / totals


def gradients(inputs, targets, parameters):
    logits, (hidden, branch, residual) = forward(inputs, parameters)
    loss, probabilities = cross_entropy(logits, targets)
    delta = (probabilities - targets) / len(targets)
    residual_gradient = delta @ parameters[4].T
    branch_gradient = np.float32(0.5) * residual_gradient * (branch > 0)
    hidden_gradient = (residual_gradient + branch_gradient @ parameters[2].T) * (hidden > 0)
    return loss, [
        inputs.T @ hidden_gradient, hidden_gradient.sum(axis=0),
        hidden.T @ branch_gradient, branch_gradient.sum(axis=0),
        residual.T @ delta, delta.sum(axis=0),
    ]


def train(training, evaluation, config, seed):
    inputs, labels = training
    eval_inputs, eval_labels = evaluation
    rng = np.random.default_rng(seed)
    augmentation = np.random.default_rng([seed, 1])
    parameters = initialize(rng)
    momentum = [np.zeros_like(p) for p in parameters]
    sample_count = UPDATES * BATCH_SIZE
    batches = np.concatenate([
        rng.permutation(len(inputs))
        for _ in range(math.ceil(sample_count / len(inputs)))
    ])[:sample_count].reshape(UPDATES, BATCH_SIZE)
    rates = config.get("rates", STEP_DECAY)
    alpha = config.get("alpha", 0)
    epsilon = config.get("epsilon", 0)
    regularize_through = config.get("until_block", 8) * 32
    classes = np.eye(10, dtype=np.float32)
    clean_targets = classes[labels]
    eval_targets = classes[eval_labels]
    accuracy = {}
    for update, batch in enumerate(batches, 1):
        x, y = inputs[batch], clean_targets[batch]
        if update <= regularize_through:
            if alpha:
                mix = np.float32(augmentation.beta(alpha, alpha))
                partner = augmentation.permutation(len(batch))
                x = mix * x + (1 - mix) * x[partner]
                y = mix * y + (1 - mix) * y[partner]
            if epsilon:
                y = (1 - epsilon) * y + epsilon / 10
        loss, derivative = gradients(x, y, parameters)
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at update {update}, seed {seed}")
        rate = np.float32(rates[(update - 1) // 32])
        for i, (parameter, gradient, velocity) in enumerate(zip(parameters, derivative, momentum)):
            if i % 2 == 0:
                gradient += np.float32(0.0005) * parameter
            velocity *= np.float32(0.9)
            velocity += gradient
            parameter -= rate * velocity
        if update in CHECKPOINTS:
            logits, _ = forward(eval_inputs, parameters)
            accuracy[update] = float((logits.argmax(axis=1) == eval_labels).mean())
    nll, _ = cross_entropy(logits, eval_targets)
    return {
        "seed": seed,
        "early_accuracy": (accuracy[64] + accuracy[128]) / 2,
        "final_accuracy": accuracy[256],
        "nll": float(nll),
    }
