"""Fit and compare exact and particle routing over a fixed bank of maps."""

from collections import Counter
from dataclasses import dataclass
import re

import numpy as np


_DEMONSTRATIONS = (
    "Q: What is the capital of France?\nA: Paris\n"
    "Q: Who wrote Hamlet?\nA: William Shakespeare\n"
)


def _tokens(row):
    question = row["question"].removeprefix(_DEMONSTRATIONS)
    question = question.removeprefix("Q: ").removesuffix("\nA:")
    question = question.casefold().replace(row["subj"].casefold(), " subject_marker ")
    return [token for token in re.split(r"\W+", question) if token]


def _probabilities(log_weights):
    weights = np.exp(log_weights - np.max(log_weights))
    return weights / weights.sum()


@dataclass
class Router:
    labels: list[str]
    _vocabulary: dict[str, int]
    _log_prior: np.ndarray
    _log_likelihood: np.ndarray

    def _indices(self, row):
        return [self._vocabulary.get(token, 0) for token in _tokens(row)]

    def _updates(self, row):
        indices = self._indices(row)
        width, extra = divmod(len(indices), 3)
        start = 0
        for part in range(3):
            end = start + width + (part < extra)
            yield self._log_likelihood[:, indices[start:end]].sum(axis=1)
            start = end

    def posterior(self, row):
        """Return exact map probabilities after each of the three parts."""
        log_weights = self._log_prior.copy()
        posteriors = []
        for update in self._updates(row):
            log_weights += update
            posteriors.append(_probabilities(log_weights))
        return np.stack(posteriors)

    def complete_posterior(self, row):
        """Score the entire question in one update for the Stage B check."""
        evidence = self._log_likelihood[:, self._indices(row)].sum(axis=1)
        return _probabilities(self._log_prior + evidence)

    def choose(self, probs):
        """Choose a map using the Stage B confidence threshold."""
        index = int(np.argmax(probs))
        return self.labels[index] if probs[index] >= 0.6 else "global"

    def particles(self, row, count, seed):
        """Estimate each prefix posterior before any resampling at that part."""
        if count < 1:
            raise ValueError("particle count must be positive")
        rng = np.random.default_rng(seed)
        labels = rng.choice(len(self.labels), size=count, p=np.exp(self._log_prior))
        log_weights = np.zeros(count)
        posteriors = []
        for update in self._updates(row):
            log_weights += update[labels]
            weights = _probabilities(log_weights)
            posteriors.append(np.bincount(labels, weights, minlength=len(self.labels)))
            if 1 / np.dot(weights, weights) < count / 2:
                positions = (rng.random() + np.arange(count)) / count
                cumulative = np.cumsum(weights)
                cumulative[-1] = 1.0
                labels = labels[np.searchsorted(cumulative, positions, side="right")]
                log_weights.fill(0)
        return np.stack(posteriors)


def fit_router(fit_rows, relations):
    """Fit empirical class priors and add-one multinomial token likelihoods."""
    labels = ["global", *relations]
    label_indices = {label: index for index, label in enumerate(labels)}
    if len(label_indices) != len(labels):
        raise ValueError("specialist relations must be distinct and exclude global")
    class_counts = np.zeros(len(labels), dtype=int)
    token_counts = [Counter() for _ in labels]
    vocabulary = {}
    for row in fit_rows:
        label = label_indices.get(row["relation"], 0)
        class_counts[label] += 1
        for token in _tokens(row):
            vocabulary.setdefault(token, len(vocabulary) + 1)
            token_counts[label][token] += 1
    if not class_counts.sum():
        raise ValueError("at least one fit row is required")
    counts = np.ones((len(labels), len(vocabulary) + 1))
    for label, counter in enumerate(token_counts):
        for token, count in counter.items():
            counts[label, vocabulary[token]] += count
    log_likelihood = np.log(counts / counts.sum(axis=1, keepdims=True))
    log_prior = np.full(len(labels), -np.inf)
    observed = class_counts > 0
    log_prior[observed] = np.log(class_counts[observed] / class_counts.sum())
    return Router(labels, vocabulary, log_prior, log_likelihood)


def oracle_score(*correctness):
    """Return the fraction of rows answered correctly by any candidate."""
    return float(np.logical_or.reduce(correctness).mean())
