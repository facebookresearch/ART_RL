# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Restart-at-any-point proofs: the resume journal alone, then the whole
controller SIGKILLed at random moments in the simulator (``resume_sim.py``)."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest

from backbone.torchtitan.rl.resume_journal import ResumeJournal
from backbone.torchtitan.rl.rollout.rollouter import sample_seed
from tests.rl import resume_sim


def _group(group_id, *, position, v_max):
    turn = SimpleNamespace(max_policy_version=v_max)
    return SimpleNamespace(
        group_id=group_id,
        rollouts=[SimpleNamespace(turns=[turn])],
        lineage={"task_id": "t", "sample_revision": "r", "stream_position": position},
    )


def _lineage(position):
    return {"task_id": "t", "sample_revision": "r", "stream_position": position}


def test_spooled_group_is_reused_only_for_the_same_occurrence(tmp_path):
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    journal.spool_group(_group(3, position=7, v_max=2))
    assert journal.take_group(group_id=3, lineage=_lineage(8), max_policy_version=5) is None
    journal.spool_group(_group(3, position=7, v_max=2))
    group = journal.take_group(group_id=3, lineage=_lineage(7), max_policy_version=5)
    assert group is not None and group.group_id == 3


def test_spooled_group_from_a_rolled_back_policy_is_rejected(tmp_path):
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    journal.spool_group(_group(3, position=7, v_max=6))
    assert journal.take_group(group_id=3, lineage=_lineage(7), max_policy_version=5) is None


def test_resume_drops_groups_sampled_by_rolled_back_policies(tmp_path):
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    journal.spool_group(_group(1, position=1, v_max=4))
    journal.spool_group(_group(2, position=2, v_max=6))
    journal.discard_groups_sampled_after(5)
    assert sorted(p.name for p in journal.groups_dir.iterdir()) == ["g1-v4.pt"]


_LAYOUT = {"dp_degree": 1, "local_batch_size": 4, "seq_len": 64}


def _commit(journal, step, *, pending=frozenset(), next_group_id=0, batch=True):
    if batch:
        journal.write_batch(step=step, batch={"step": step}, layout=_LAYOUT)
    journal.commit_step(
        step=step,
        layout=_LAYOUT,
        training_data_state=pickle.dumps({"step": step}),
    )
    return journal.collect(pending_group_ids=set(pending), next_group_id=next_group_id)


def _checkpoint(folder, step, *, complete=True):
    (folder / f"step-{step}").mkdir()
    if complete:
        (folder / f"step-{step}" / ".metadata").write_text("")


def test_commit_drops_settled_groups_but_keeps_pending_and_newer_ones(tmp_path):
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    for group_id in range(6):
        journal.spool_group(_group(group_id, position=group_id, v_max=0))
    assert _commit(journal, 1, pending={1, 3}, next_group_id=4) == (2, 0)
    # 0 and 2 are settled; 4 and 5 were admitted after the snapshot.
    assert sorted(p.name for p in journal.groups_dir.iterdir()) == [
        "g1-v0.pt",
        "g3-v0.pt",
        "g4-v0.pt",
        "g5-v0.pt",
    ]
    # A restarted journal finds them without touching the disk per id.
    assert ResumeJournal(checkpoint_folder=str(tmp_path)).has_group(4)


def test_steps_are_pruned_up_to_the_newest_complete_checkpoint(tmp_path):
    # SWE_CKPT_KEEP_EVERY keeps an old milestone forever; pruning by the oldest
    # checkpoint would then keep every step record after it.
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    _checkpoint(tmp_path, 20)  # milestone
    for step in range(21, 39):
        _commit(journal, step)
    _checkpoint(tmp_path, 38)
    _checkpoint(tmp_path, 40, complete=False)  # unfinished async save
    _commit(journal, 39)
    _commit(journal, 40)
    assert [s.step for s in journal.steps_after(38, last_step=100)] == [39, 40]
    assert journal.steps_after(20, last_step=100) == []


def test_a_step_counts_only_with_its_batch_and_commit_and_up_to_the_last_step(tmp_path):
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    _commit(journal, 1)
    _commit(journal, 2)
    journal.write_batch(step=3, batch={}, layout=_LAYOUT)  # killed before its commit
    with pytest.raises(FileNotFoundError):
        _commit(journal, 4, batch=False)
    assert [s.step for s in journal.steps_after(0, last_step=10)] == [1, 2]
    assert [s.step for s in journal.steps_after(0, last_step=1)] == [1]
    assert journal.steps_after(0, last_step=10)[1].load_batch() == {"step": 2}
    journal.discard_steps_after(1)
    assert sorted(p.name for p in journal.steps_dir.iterdir()) == [
        "step-1.batch.pt",
        "step-1.pt",
    ]


def test_validation_groups_are_never_spooled(tmp_path):
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    with pytest.raises(ValueError):
        journal.spool_group(_group(-3, position=0, v_max=0))


def test_sample_seed_differs_across_groups_and_stays_non_negative():
    seeds = {sample_seed(42, group_id, i) for group_id in range(-3, 50) for i in range(16)}
    assert len(seeds) == 53 * 16
    assert min(seeds) >= 0


def test_uninterrupted_simulated_run_satisfies_the_invariants(tmp_path):
    cfg = resume_sim.SimConfig(seed=0)
    resume_sim.run_until_done(workdir=tmp_path, cfg=cfg, kill_delays=[])
    result = resume_sim.verify(tmp_path, cfg, allow_stale=True)
    assert result["problems"] == []
    assert result["attempts"] == 1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_simulated_run_killed_at_random_moments_loses_nothing(tmp_path, seed):
    cfg = resume_sim.SimConfig(seed=seed)
    result = resume_sim.trial(tmp_path, cfg, num_kills=5, allow_stale=True)
    assert result["problems"] == [], result
    assert result["attempts"] > 1, result


def test_resume_onto_another_trainer_layout_starts_from_the_checkpoint(tmp_path):
    # Every attempt after the first packs batches differently, so no journaled
    # step can be replayed: each resume must fall back to its checkpoint and the
    # run must still lose nothing.
    cfg = resume_sim.SimConfig(seed=7, vary_layout_per_attempt=True)
    result = resume_sim.trial(tmp_path, cfg, num_kills=4, allow_stale=True)
    assert result["problems"] == [], result
    assert result["layout_mismatches"] > 0, result
    assert result["replayed_steps"] == 0, result


def test_without_stale_drops_every_served_position_is_accounted_for(tmp_path):
    # A wide off-policy window drops nothing as stale, so every served position
    # must be trained, untrainable or still pending: no other way to vanish.
    cfg = resume_sim.SimConfig(seed=4, max_offpolicy_steps=1000)
    result = resume_sim.trial(tmp_path, cfg, num_kills=5, allow_stale=False)
    assert result["problems"] == [], result


def test_kill_after_the_last_step_before_its_checkpoint_still_saves_it(tmp_path):
    # The last step is journaled but its checkpoint never finished: the resume
    # replays it, has no step left to run, and must still write the final save.
    import shutil

    cfg = resume_sim.SimConfig(seed=5)
    resume_sim.run_until_done(workdir=tmp_path, cfg=cfg, kill_delays=[])
    last = tmp_path / "checkpoints" / f"step-{cfg.num_training_steps}"
    shutil.rmtree(last)
    (tmp_path / "done.json").unlink()
    resume_sim.run_until_done(workdir=tmp_path, cfg=cfg, kill_delays=[])
    assert (last / ".metadata").exists()
    assert resume_sim.verify(tmp_path, cfg, allow_stale=True)["problems"] == []


def _real_group(group_id, *, num_rollouts, num_turns, step_tokens, as_tuple=False):
    from backbone.torchtitan.rl.rollout.types import (
        Rollout,
        RolloutGroup,
        RolloutStatus,
        RolloutTurn,
    )
    from backbone.torchtitan.rl.types import RolloutTurnID

    rollouts = []
    for r in range(num_rollouts):
        context, turns = [], []
        for t in range(num_turns):
            context = context + list(range(t * step_tokens, (t + 1) * step_tokens))
            if t == num_turns // 2:
                context = context[: len(context) // 2] + [7] * 10  # a truncated context
            prompt = tuple(context) if as_tuple else list(context)
            turns.append(
                RolloutTurn(
                    rollout_id=RolloutTurnID(group_id=group_id, rollout_id=r, turn_id=t),
                    prompt_token_ids=prompt,
                    completion_token_ids=[1, 2, 3],
                    completion_logprobs=[-0.1, -0.2, -0.3],
                    min_policy_version=0,
                    max_policy_version=0,
                )
            )
        rollouts.append(
            Rollout(group_id=group_id, rollout_id=r, turns=turns,
                    status=RolloutStatus.COMPLETED, reward=1.0, advantage=0.0)
        )
    return RolloutGroup(group_id=group_id, rollouts=rollouts, metrics=[],
                        lineage=_lineage(group_id))


@pytest.mark.parametrize("as_tuple", [False, True])
def test_spooled_group_reads_back_identical_and_leaves_the_live_group_alone(tmp_path, as_tuple):
    group = _real_group(5, num_rollouts=3, num_turns=8, step_tokens=50, as_tuple=as_tuple)
    before = [[turn.prompt_token_ids for turn in r.turns] for r in group.rollouts]
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    journal.spool_group(group)
    assert [[turn.prompt_token_ids for turn in r.turns] for r in group.rollouts] == before
    back = journal.take_group(group_id=5, lineage=_lineage(5), max_policy_version=0)
    assert [[turn.prompt_token_ids for turn in r.turns] for r in back.rollouts] == before
    assert type(back.rollouts[0].turns[0].prompt_token_ids) is (tuple if as_tuple else list)


def test_archive_keeps_every_file_the_journal_drops(tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_RESUME_JOURNAL_ARCHIVE", "1")
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    for group_id in range(3):
        journal.spool_group(_group(group_id, position=group_id, v_max=0))
    journal.spool_group(_group(2, position=2, v_max=1))  # re-spooled: g2-v0 superseded
    _checkpoint(tmp_path, 1)
    assert _commit(journal, 1, pending={1}, next_group_id=3) == (2, 2)
    archive = journal.root / "archive"
    assert sorted(p.name for p in journal.groups_dir.iterdir()) == ["g1-v0.pt"]
    assert sorted(p.name for p in (archive / "groups").iterdir()) == [
        "g0-v0.pt",
        "g2-v0.pt",
        "g2-v1.pt",
    ]
    # Step commits are kept; batches (packed from the groups) are not.
    assert sorted(p.name for p in (archive / "steps").iterdir()) == ["step-1.pt"]
    assert list(journal.steps_dir.iterdir()) == []
    # Archived files are not picked up again as spooled groups.
    assert not ResumeJournal(checkpoint_folder=str(tmp_path)).has_group(0)


def test_archive_to_an_absolute_path_and_name_collisions(tmp_path, monkeypatch):
    target = tmp_path / "keep"
    monkeypatch.setenv("SWE_RESUME_JOURNAL_ARCHIVE", str(target))
    journal = ResumeJournal(checkpoint_folder=str(tmp_path / "ckpt"))
    for _ in range(2):
        journal.spool_group(_group(5, position=5, v_max=3))
        journal.discard_groups_sampled_after(2)
    names = sorted(p.name for p in (target / "groups").iterdir())
    assert len(names) == 2 and names[0] == "g5-v3.pt" and names[1].startswith("g5-v3.pt.")


def test_archive_off_by_default_deletes(tmp_path, monkeypatch):
    monkeypatch.delenv("SWE_RESUME_JOURNAL_ARCHIVE", raising=False)
    journal = ResumeJournal(checkpoint_folder=str(tmp_path))
    journal.spool_group(_group(0, position=0, v_max=0))
    _commit(journal, 1, next_group_id=1)
    assert not (journal.root / "archive").exists()
    assert list(journal.groups_dir.iterdir()) == []


def test_archive_rejects_a_relative_path(tmp_path, monkeypatch):
    monkeypatch.setenv("SWE_RESUME_JOURNAL_ARCHIVE", "rel/dir")
    with pytest.raises(ValueError):
        ResumeJournal(checkpoint_folder=str(tmp_path))
