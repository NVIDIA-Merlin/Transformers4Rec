# Copyright (c) 2021, NVIDIA CORPORATION.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

import pytest
import torch

from transformers4rec.torch.model.prediction_task import LogUniformSampler


@pytest.mark.parametrize("seed", [0, 17, 123])
def test_non_unique_sampling_preserves_multinomial_draws(seed):
    sampler = LogUniformSampler(max_n_samples=128, max_id=10, unique_sampling=False)
    labels = torch.tensor([1, 4], dtype=torch.long)
    torch.manual_seed(seed)
    expected = torch.multinomial(sampler.dist, 128, replacement=True)
    torch.manual_seed(seed)
    samples, true_probs, sample_probs = sampler.sample(labels)
    torch.testing.assert_close(samples, expected)
    assert samples.unique().numel() < samples.numel()
    torch.testing.assert_close(true_probs, sampler.dist[labels])
    torch.testing.assert_close(sample_probs, sampler.dist[samples])


def test_unique_sampling_keeps_unique_candidates_and_inclusion_probabilities():
    sampler = LogUniformSampler(max_n_samples=5, max_id=20, unique_sampling=True)
    labels = torch.tensor([1, 4], dtype=torch.long)
    samples, true_probs, sample_probs = sampler.sample(labels)
    assert samples.numel() <= 5
    assert samples.unique().numel() == samples.numel()
    torch.testing.assert_close(true_probs, sampler.unique_sampling_dist[labels])
    torch.testing.assert_close(sample_probs, sampler.unique_sampling_dist[samples])
