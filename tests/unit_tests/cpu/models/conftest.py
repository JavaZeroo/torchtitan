# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from functools import partial

import pytest
from torchtitan.models.common.attention import sparse_indexer


@pytest.fixture(autouse=True)
def reference_lightning_indexer(monkeypatch):
    monkeypatch.setattr(
        sparse_indexer,
        "lightning_indexer",
        partial(sparse_indexer.lightning_indexer, impl="reference"),
    )
