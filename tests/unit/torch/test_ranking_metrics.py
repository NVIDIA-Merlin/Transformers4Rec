#
# Copyright (c) 2021, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import math

import pytest
import torch

import transformers4rec.torch as tr
from transformers4rec.torch.ranking_metric import MeanReciprocalRankAt, NDCGAt, RecallAt

# fixed parameters for tests
list_metrics = list(tr.ranking_metric.ranking_metrics_registry.keys())


# Test length of output equal to number of cutoffs
@pytest.mark.parametrize("metric", list_metrics)
def test_avg_precision_at(torch_ranking_metrics_inputs, metric):
    metric = tr.ranking_metric.ranking_metrics_registry[metric]
    metric.top_ks = torch_ranking_metrics_inputs["ks"]
    result = metric(
        torch_ranking_metrics_inputs["scores"], torch_ranking_metrics_inputs["labels_one_hot"]
    )
    assert len(result) == len(torch_ranking_metrics_inputs["ks"])


# Test label one hot encoding
@pytest.mark.parametrize("metric", list_metrics)
def test_score_with_transform_onehot(torch_ranking_metrics_inputs, metric):
    metric = tr.ranking_metric.ranking_metrics_registry[metric]
    metric.top_ks = torch_ranking_metrics_inputs["ks"]
    metric.labels_onehot = True
    result = metric(torch_ranking_metrics_inputs["scores"], torch_ranking_metrics_inputs["labels"])
    assert len(result) == len(torch_ranking_metrics_inputs["ks"])


def test_mean_recipricol_rank():
    metric = MeanReciprocalRankAt()
    metric.top_ks = [1, 2, 3, 4]
    metric.labels_onehot = False
    result = metric(
        torch.tensor(
            [[1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1]]
        ),
        torch.tensor(
            [[0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0]]
        ),
    )
    assert torch.all(
        torch.lt(
            torch.abs(torch.add(result, -torch.tensor([0.3333, 0.3333, 0.4444, 0.4444]))), 1e-3
        )
    )


def test_recall_at():
    metric = RecallAt([1, 2, 3, 4], labels_onehot=False)
    result = metric(
        torch.tensor(
            [[1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1]]
        ),
        torch.tensor(
            [[0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0]]
        ),
    )
    assert torch.all(
        torch.lt(
            torch.abs(torch.add(result, -torch.tensor([0.3333, 0.3333, 0.6667, 0.6667]))), 1e-3
        )
    )


def test_recall_at_3d():
    metric = RecallAt([1, 2, 3, 4], labels_onehot=False)
    result = metric(
        torch.tensor(
            [
                [[1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1]],
                [[1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1]],
            ]
        ),
        torch.tensor(
            [
                [[0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1, 0, 0, 0]],
                [[0, 0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0, 0]],
            ]
        ),
    )
    assert torch.all(
        torch.lt(torch.abs(torch.add(result, -torch.tensor([0.25, 0.25, 0.75, 0.75]))), 1e-3)
    )


@pytest.mark.parametrize("cutoff", [4, [4]])
def test_recall_at_single_metric(cutoff):
    metric = RecallAt(cutoff, labels_onehot=False)
    result = metric(
        torch.tensor(
            [[1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 4, 3, 2, 1]]
        ),
        torch.tensor(
            [[0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0]]
        ),
    )
    assert torch.all(torch.lt(torch.abs(torch.add(result, -torch.tensor([0.6667]))), 1e-3))


def test_ndcg_at_counts_relevant_items_outside_top_k():
    # Items 1, 2 and 7 are relevant; only item 7 is ranked inside the top 5 (at rank 5).
    scores = torch.tensor([[0.1, 0.05, 0.02, 0.6, 0.5, 0.4, 0.3, 0.2, 0.01, 0.0]])
    labels = torch.tensor([[0, 1, 1, 0, 0, 0, 0, 1, 0, 0]])
    # The ideal ranking still holds all three relevant items, although two of them
    # are outside the largest cut-off.
    result = NDCGAt(top_ks=[3, 5], labels_onehot=False)(scores, labels)
    ideal_at_3 = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    at_5 = (1 / math.log2(6)) / ideal_at_3
    assert torch.allclose(result, torch.tensor([0.0, at_5]), atol=1e-5)


def test_ndcg_at_single_target():
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.3], [0.8, 0.1, 0.2, 0.7]])
    labels = torch.tensor([2, 3])
    result = NDCGAt(top_ks=[1, 2], labels_onehot=True)(scores, labels)
    # target 2 is ranked second for the first user, target 3 second for the other user
    expected = torch.tensor([0.0, 1 / math.log2(3)])
    assert torch.allclose(result, expected, atol=1e-5)


# TODO: Compare the metrics @K between pytorch and numpy
@pytest.mark.parametrize("metric", list_metrics)
def test_numpy_comparison(metric):
    pass
