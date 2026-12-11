# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hot-reload re-insertion (TMaxDataset.Config.reinsert_window_samples)."""

from __future__ import annotations

import json
import pickle

import pytest

from backbone.torchtitan.tmax.data import is_reinserted, TMaxDataset

_NUM_ROWS = 10
_WINDOW = 6
_LEGACY_STATE_KEYS = {
    "rng_state",
    "order",
    "ordered_task_ids",
    "pos",
    "epoch",
    "stream_position",
    "stream_id",
}


def _row(index: int, version: int) -> str:
    return json.dumps(
        {
            "metadata": {
                "instance_id": f"task-{index}",
                "image": "example/image",
                "tmax": {"test_sh": f"exit 0  # v{version}"},
            }
        }
    )


def _publish(path, versions: dict[int, int]) -> None:
    """Write the mix with row i at ``versions.get(i, 0)`` (atomic replace)."""
    incoming = path.with_suffix(".incoming")
    incoming.write_text(
        "\n".join(_row(i, versions.get(i, 0)) for i in range(_NUM_ROWS)) + "\n"
    )
    incoming.replace(path)


def _dataset(path, *, window: int, shuffle: bool = False) -> TMaxDataset:
    return TMaxDataset(
        TMaxDataset.Config(
            data_path=str(path),
            shuffle=shuffle,
            seed=7,
            reinsert_window_samples=window,
        )
    )


def _reload(dataset: TMaxDataset) -> list[dict]:
    # Some filesystems keep the old mtime across a rapid replace; force a change.
    dataset._data_mtime = -1
    dataset._maybe_reload(min_interval_sec=0)
    return dataset.drain_lineage_events()


def _draws(dataset: TMaxDataset, n: int):
    return [next(dataset) for _ in range(n)]


def _key(sample):
    return (
        sample.lineage.task_id,
        sample.lineage.stream_position,
        sample.lineage.dataset_epoch,
        sample.lineage.dataset_position,
        sample.lineage.sample_revision,
        is_reinserted(sample),
    )


@pytest.fixture
def mix(tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_DATA_HOT_RELOAD", "1")
    path = tmp_path / "tmax.jsonl"
    _publish(path, {})
    return path


@pytest.mark.parametrize("shuffle", [False, True])
def test_off_matches_plain_hot_reload(mix, shuffle) -> None:
    """window=0: the stream and the checkpoint state are those without the feature."""
    plain = _dataset(mix, window=0, shuffle=shuffle)
    untouched = _dataset(mix, window=0, shuffle=shuffle)
    first = _draws(plain, 4)
    _draws(untouched, 4)
    drawn_id = int(first[1].lineage.task_id.split("-")[1])
    _publish(mix, {drawn_id: 1})
    events = _reload(plain)
    rest = _draws(plain, 2 * _NUM_ROWS)
    reference = _draws(untouched, 2 * _NUM_ROWS)

    assert "reinserts" not in events[0]
    assert set(plain.state_dict()) == _LEGACY_STATE_KEYS
    assert not any(is_reinserted(s) for s in first + rest)
    assert [(s.lineage.task_id, s.lineage.stream_position) for s in rest] == [
        (s.lineage.task_id, s.lineage.stream_position) for s in reference
    ]


def test_reinserts_a_drawn_task_inside_the_window(mix) -> None:
    dataset = _dataset(mix, window=_WINDOW)
    before = _draws(dataset, 3)  # task-0..2 drawn
    _publish(mix, {0: 1, 7: 1})  # task-0 drawn already, task-7 not yet
    events = _reload(dataset)
    stream_at_reload = dataset._stream_position

    reinserts = events[0]["reinserts"]
    assert [r["task_id"] for r in reinserts] == ["task-0"]
    offset = reinserts[0]["offset"]
    assert 1 <= offset <= _WINDOW
    target = reinserts[0]["target_stream_position"]
    assert target == stream_at_reload + offset

    after = _draws(dataset, _NUM_ROWS)
    extra = [s for s in after if is_reinserted(s)]
    assert len(extra) == 1
    sample = extra[0]
    assert sample.lineage.task_id == "task-0"
    assert sample.lineage.stream_position == target
    assert sample.lineage.dataset_position == -1
    assert sample.lineage.dataset_epoch == 0
    assert sample.lineage.sample_revision != before[0].lineage.sample_revision
    # The regular order is untouched: task-3.. in sequence, then the next epoch.
    regular = [s.lineage.task_id for s in after if not is_reinserted(s)]
    assert regular[:7] == [f"task-{i}" for i in range(3, _NUM_ROWS)]
    assert regular[7] == "task-0" and after[-1].lineage.dataset_epoch == 1


def test_offset_is_seeded_by_seed_epoch_and_task(mix) -> None:
    a = _dataset(mix, window=_WINDOW)
    b = _dataset(mix, window=_WINDOW)
    offsets = {a._reinsert_offset(f"task-{i}") for i in range(_NUM_ROWS)}
    assert all(1 <= o <= _WINDOW for o in offsets)
    assert [a._reinsert_offset(f"task-{i}") for i in range(_NUM_ROWS)] == [
        b._reinsert_offset(f"task-{i}") for i in range(_NUM_ROWS)
    ]


def test_at_most_once_per_task_per_epoch(mix) -> None:
    dataset = _dataset(mix, window=_WINDOW)
    _draws(dataset, 2)
    _publish(mix, {0: 1})
    assert len(_reload(dataset)[0]["reinserts"]) == 1
    served = _draws(dataset, _WINDOW + 1)
    assert sum(is_reinserted(s) for s in served) == 1

    # The re-inserted version was zero-std too and got rewritten again: no
    # second re-insertion this epoch.
    _publish(mix, {0: 2})
    assert _reload(dataset)[0]["reinserts"] == []
    rest = _draws(dataset, _NUM_ROWS)
    assert not any(is_reinserted(s) for s in rest)

    # Next epoch it may be re-inserted again.
    assert dataset._epoch == 1 and dataset._pos >= 1  # task-0 drawn in epoch 1
    _publish(mix, {0: 3})
    reinserts = _reload(dataset)[0]["reinserts"]
    assert [(r["task_id"], r["dataset_epoch"]) for r in reinserts] == [("task-0", 1)]


def test_rewritten_twice_before_served_is_inserted_once_with_newest(mix) -> None:
    dataset = _dataset(mix, window=_WINDOW)
    _draws(dataset, 2)
    _publish(mix, {1: 1})
    assert len(_reload(dataset)[0]["reinserts"]) == 1
    _publish(mix, {1: 2})
    assert _reload(dataset)[0]["reinserts"] == []
    newest = dataset._sample_revisions[1]
    served = [s for s in _draws(dataset, _WINDOW + 1) if is_reinserted(s)]
    assert [s.lineage.sample_revision for s in served] == [newest]


def test_no_reinsert_once_the_epoch_is_exhausted(mix) -> None:
    dataset = _dataset(mix, window=_WINDOW)
    _draws(dataset, _NUM_ROWS)  # whole epoch drawn; next draw starts epoch 1
    _publish(mix, {4: 1})
    assert _reload(dataset)[0]["reinserts"] == []


def test_retired_task_is_not_served(mix) -> None:
    dataset = _dataset(mix, window=_WINDOW)
    _draws(dataset, 3)
    _publish(mix, {2: 1})
    assert len(_reload(dataset)[0]["reinserts"]) == 1
    # Republish without task-2.
    incoming = mix.with_suffix(".incoming")
    incoming.write_text(
        "\n".join(_row(i, 0) for i in range(_NUM_ROWS) if i != 2) + "\n"
    )
    incoming.replace(mix)
    _reload(dataset)
    assert dataset._reinsert_pending == []
    assert not any(is_reinserted(s) for s in _draws(dataset, _WINDOW + 2))


@pytest.mark.parametrize("shuffle", [False, True])
def test_resume_reproduces_pending_reinsertions(mix, shuffle) -> None:
    dataset = _dataset(mix, window=_WINDOW, shuffle=shuffle)
    first = _draws(dataset, 4)
    drawn = [int(s.lineage.task_id.split("-")[1]) for s in first[:2]]
    _publish(mix, {drawn[0]: 1, drawn[1]: 1})
    assert len(_reload(dataset)[0]["reinserts"]) == 2
    state = pickle.loads(pickle.dumps(dataset.state_dict()))
    assert len(state["reinsert_pending"]) == 2
    expected = [_key(s) for s in _draws(dataset, 2 * _NUM_ROWS)]

    # A restart boots from the republished mix and restores the cursor.
    resumed = _dataset(mix, window=_WINDOW, shuffle=shuffle)
    resumed.load_state_dict(state)
    got = [_key(s) for s in _draws(resumed, 2 * _NUM_ROWS)]
    assert got == expected
    assert sum(k[-1] for k in got) == 2



def test_resume_once_per_epoch_record(mix) -> None:
    dataset = _dataset(mix, window=_WINDOW)
    _draws(dataset, 2)
    _publish(mix, {0: 1})
    _reload(dataset)
    state = dataset.state_dict()
    resumed = _dataset(mix, window=_WINDOW)
    resumed.load_state_dict(state)
    _publish(mix, {0: 2})
    assert _reload(resumed)[0]["reinserts"] == []


def test_off_drops_checkpointed_reinsertions(mix) -> None:
    dataset = _dataset(mix, window=_WINDOW)
    _draws(dataset, 2)
    _publish(mix, {0: 1})
    _reload(dataset)
    state = dataset.state_dict()
    plain = _dataset(mix, window=0)
    plain.load_state_dict(state)
    assert not any(is_reinserted(s) for s in _draws(plain, _NUM_ROWS))


def test_legacy_checkpoint_loads_with_reinsert_on(mix) -> None:
    plain = _dataset(mix, window=0)
    _draws(plain, 3)
    state = plain.state_dict()
    dataset = _dataset(mix, window=_WINDOW)
    dataset.load_state_dict(state)
    assert dataset._reinsert_pending == [] and dataset._reinserted_epoch == {}
    assert next(dataset).lineage.task_id == "task-3"


# A replaced task this epoch has yet to draw (its zero-std group came from the
# previous epoch) is swapped forward when its regular draw is beyond the window.
_XWINDOW = 3


def _epoch_ids(samples) -> list[str]:
    return [s.lineage.task_id for s in samples if not is_reinserted(s)]


def test_xepoch_moves_an_undrawn_task_beyond_the_window(mix) -> None:
    dataset = _dataset(mix, window=_XWINDOW)
    _draws(dataset, 1)  # task-0; task-8 is 7 regular draws past the next one
    _publish(mix, {8: 1})
    reinserts = _reload(dataset)[0]["reinserts"]

    assert len(reinserts) == 1
    record = reinserts[0]
    assert record["task_id"] == "task-8" and record["reason"] == "xepoch"
    assert record["dataset_epoch"] == 0
    assert 1 <= record["offset"] <= _XWINDOW
    assert record["from_dataset_position"] == 8
    target = record["target_dataset_position"]
    assert target == 1 + record["offset"]
    assert dataset._reinsert_pending == []

    rest = _draws(dataset, _NUM_ROWS - 1)  # the rest of epoch 0
    assert not any(is_reinserted(s) for s in rest)
    assert all(s.lineage.dataset_epoch == 0 for s in rest)
    ids = ["task-0"] + _epoch_ids(rest)
    # Each task once: the epoch's draws are unchanged, only the order moved.
    assert sorted(ids) == sorted(f"task-{i}" for i in range(_NUM_ROWS))
    assert ids.index("task-8") == target
    assert ids[8] == f"task-{target}"  # the displaced task took task-8's slot
    moved = rest[target - 1]
    assert moved.lineage.dataset_position == target
    assert moved.lineage.sample_revision == dataset._sample_revisions[8]
    assert next(dataset).lineage.dataset_epoch == 1


def test_xepoch_leaves_an_undrawn_task_within_the_window(mix) -> None:
    dataset = _dataset(mix, window=_XWINDOW)
    _draws(dataset, 1)
    _publish(mix, {1 + _XWINDOW: 1})  # exactly _XWINDOW draws past the next one
    assert _reload(dataset)[0]["reinserts"] == []
    assert _epoch_ids(_draws(dataset, _NUM_ROWS - 1)) == [
        f"task-{i}" for i in range(1, _NUM_ROWS)
    ]


def test_xepoch_across_the_epoch_boundary(mix) -> None:
    """The signal group came from epoch 0; the reload lands early in epoch 1."""
    dataset = _dataset(mix, window=_XWINDOW)
    _draws(dataset, _NUM_ROWS + 1)  # epoch 0 and task-0 of epoch 1
    _publish(mix, {9: 1})
    reinserts = _reload(dataset)[0]["reinserts"]
    assert [(r["task_id"], r["reason"], r["dataset_epoch"]) for r in reinserts] == [
        ("task-9", "xepoch", 1)
    ]
    rest = _draws(dataset, _NUM_ROWS - 1)
    assert _epoch_ids(rest).index("task-9") + 1 == (
        reinserts[0]["target_dataset_position"]
    )
    assert sorted(_epoch_ids(rest)) == sorted(
        f"task-{i}" for i in range(1, _NUM_ROWS)
    )


def test_xepoch_counts_against_once_per_epoch(mix) -> None:
    dataset = _dataset(mix, window=_XWINDOW)
    _draws(dataset, 1)
    _publish(mix, {8: 1})
    _reload(dataset)
    _draws(dataset, _XWINDOW + 1)  # the moved task-8 is drawn
    assert dataset._reinserted_epoch == {"task-8": 0}
    _publish(mix, {8: 2})
    assert _reload(dataset)[0]["reinserts"] == []
    assert not any(is_reinserted(s) for s in _draws(dataset, _NUM_ROWS))


def test_xepoch_moves_do_not_push_each_other_back(mix) -> None:
    dataset = _dataset(mix, window=_XWINDOW)
    _draws(dataset, 1)
    _publish(mix, {7: 1, 8: 1, 9: 1})
    reinserts = _reload(dataset)[0]["reinserts"]
    assert sorted(r["task_id"] for r in reinserts) == ["task-7", "task-8", "task-9"]
    targets = [r["target_dataset_position"] for r in reinserts]
    assert len(set(targets)) == 3
    ids = ["task-0"] + _epoch_ids(_draws(dataset, _NUM_ROWS - 1))
    for record in reinserts:
        assert ids.index(record["task_id"]) == record["target_dataset_position"]
    assert sorted(ids) == sorted(f"task-{i}" for i in range(_NUM_ROWS))


def test_xepoch_mixed_with_a_drawn_reinsert(mix) -> None:
    dataset = _dataset(mix, window=_XWINDOW)
    _draws(dataset, 2)
    _publish(mix, {0: 1, 9: 1})
    reinserts = _reload(dataset)[0]["reinserts"]
    assert {r["task_id"]: r["reason"] for r in reinserts} == {
        "task-0": "drawn",
        "task-9": "xepoch",
    }
    rest = _draws(dataset, _NUM_ROWS - 2 + 1)
    assert [s.lineage.task_id for s in rest if is_reinserted(s)] == ["task-0"]
    assert sorted(_epoch_ids(rest)) == sorted(
        f"task-{i}" for i in range(2, _NUM_ROWS)
    )


@pytest.mark.parametrize("shuffle", [False, True])
def test_resume_after_xepoch_move(mix, shuffle) -> None:
    dataset = _dataset(mix, window=_XWINDOW, shuffle=shuffle)
    _draws(dataset, 1)
    far = dataset._samples[dataset._order[-1]].instance_id
    _publish(mix, {int(far.split("-")[1]): 1})
    assert [r["reason"] for r in _reload(dataset)[0]["reinserts"]] == ["xepoch"]
    state = pickle.loads(pickle.dumps(dataset.state_dict()))
    assert set(state) == _LEGACY_STATE_KEYS | {"reinsert_pending", "reinserted_epoch"}
    expected = [_key(s) for s in _draws(dataset, 2 * _NUM_ROWS)]

    resumed = _dataset(mix, window=_XWINDOW, shuffle=shuffle)
    resumed.load_state_dict(state)
    assert [_key(s) for s in _draws(resumed, 2 * _NUM_ROWS)] == expected


def test_pre_xepoch_checkpoint_state_loads(mix) -> None:
    """A state written before the xepoch move existed (same keys, same value
    types) restores, and the restored dataset applies the move."""
    old_state = {
        "rng_state": _dataset(mix, window=0).state_dict()["rng_state"],
        "order": list(range(_NUM_ROWS)),
        "ordered_task_ids": [f"task-{i}" for i in range(_NUM_ROWS)],
        "pos": 2,
        "epoch": 0,
        "stream_position": 3,
        "stream_id": "0123abcd",
        "reinsert_pending": [[5, "task-0", 0]],
        "reinserted_epoch": {"task-0": 0},
    }
    dataset = _dataset(mix, window=_XWINDOW)
    dataset.load_state_dict(pickle.loads(pickle.dumps(old_state)))
    assert dataset._reinsert_pending == [(5, "task-0", 0)]
    assert dataset._reinserted_epoch == {"task-0": 0}
    assert set(dataset.state_dict()) == set(old_state)

    _publish(mix, {9: 1})
    reinserts = _reload(dataset)[0]["reinserts"]
    assert [(r["task_id"], r["reason"]) for r in reinserts] == [("task-9", "xepoch")]
    rest = _draws(dataset, _NUM_ROWS - 2 + 1)
    assert [s.lineage.task_id for s in rest if is_reinserted(s)] == ["task-0"]
    assert sorted(_epoch_ids(rest)) == sorted(
        f"task-{i}" for i in range(2, _NUM_ROWS)
    )
