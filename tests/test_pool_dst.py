"""Seeded deterministic simulation tests (DST) for All-GPU pool, Tail-Split, and ShmLayerRing."""

from __future__ import annotations

import random
from pathlib import Path

from pack_llama.pool import (
    PoolEvent,
    ShmLayerRing,
    build_ladder_tasks,
    init_pool,
    min_gpus_for_layer,
    probe_host,
    step_pool,
)
from pack_llama.specs import GpuInfo


def _make_gpus(specs: list[tuple[str, float, float]]) -> tuple[GpuInfo, ...]:
    return tuple(
        GpuInfo(index=i, name=name, vram_gb=vram, tile_tps=tps)
        for i, (name, vram, tps) in enumerate(specs)
    )


def _assert_pool_invariants(state) -> None:
    seen: list[int] = list(state.free_gpus)
    for job in state.active.values():
        seen.extend(job.gpus)
    assert len(seen) == len(set(seen)), f"double-assigned GPU detected: {seen}"
    live = {g.index for g in state.gpus} - set(state.lost_gpus)
    assert set(seen) == live, f"GPU leak detected: accounted={set(seen)}, live={live}"


def test_probe_host_has_no_mojo_and_ladder_gates_polish_at_3bpw(tmp_path: Path) -> None:
    profile = probe_host(tmp_path)
    assert not hasattr(profile, "has_mojo")
    assert profile.disk_free_gb >= 0.0

    tasks = build_ladder_tasks([2.0, 3.0, 3.5, 4.0], enable_verify=True)
    polish_ids = {t.task_id for t in tasks if t.stage == "polish"}
    assert polish_ids == {"polish:2.00", "polish:3.00"}


def test_tail_split_donates_freed_gpus_on_8gpu_7rung_ladder() -> None:
    gpus = _make_gpus([("RTX 5090", 32.0, 1.6)] * 8)
    tasks = build_ladder_tasks([2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0], enable_verify=True)
    state, _ = step_pool(init_pool(gpus, tasks), PoolEvent(kind="tick", now=0.0))
    _assert_pool_invariants(state)

    # 8 GPUs on 7 rungs -> 1 GPU immediately boosts the heaviest rung (2.0 bpw).
    assert len(state.free_gpus) == 0
    assert len(state.active["quant:2.00"].gpus) == 2

    # Finish fast 6.0 bpw -> its freed GPU steals verify:6.00; once verify:6.00 finishes, it donates via Tail-Split.
    state, _ = step_pool(state, PoolEvent(kind="task_done", task_id="quant:6.00", now=10.0))
    _assert_pool_invariants(state)
    assert "verify:6.00" in state.active

    state, eff2 = step_pool(state, PoolEvent(kind="task_done", task_id="verify:6.00", now=11.0))
    _assert_pool_invariants(state)
    assert any(e.kind == "donate_gpu" for e in eff2)
    assert len(state.free_gpus) == 0


def test_seeded_dst_across_1_2_4_8_and_heterogeneous_rigs() -> None:
    rig_configs = [
        [("RTX 4090", 24.0, 1.0)],
        [("RTX 5090", 32.0, 1.6), ("RTX 4090", 24.0, 1.0)],
        [("RTX 5090", 32.0, 1.6)] * 4,
        [("RTX 5090", 32.0, 1.6)] * 8,
        [("H200", 141.0, 1.5), ("A100", 80.0, 1.0), ("RTX 5090", 32.0, 1.6)],
    ]
    for seed in range(200):
        rng = random.Random(seed)
        gpus = _make_gpus(rng.choice(rig_configs))
        bits = sorted(rng.sample([2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0], k=rng.randint(1, 7)))
        tasks = build_ladder_tasks(bits, enable_verify=True, enable_draft_polish=(seed % 3 == 0))
        state, _ = step_pool(init_pool(gpus, tasks), PoolEvent(kind="tick", now=0.0))
        _assert_pool_invariants(state)

        t = 0.0
        steps = 0
        dropped_once = False
        while not state.is_done:
            steps += 1
            assert steps < 500, f"deadlock on seed={seed}"
            t += 1.0
            active_ids = sorted(state.active.keys())
            assert active_ids, f"stalled with pending={state.pending} on seed={seed}"

            # Occasionally simulate spot GPU loss when >1 GPU is live.
            if not dropped_once and len(gpus) > 1 and rng.random() < 0.15:
                dropped_once = True
                victim = rng.choice([g.index for g in gpus])
                state, _ = step_pool(state, PoolEvent(kind="gpu_lost", gpu_id=victim, now=t))
                _assert_pool_invariants(state)
                continue

            tid = rng.choice(active_ids)
            if rng.random() < 0.3:
                state, _ = step_pool(state, PoolEvent(kind="progress", task_id=tid, progress=0.5, now=t))
            else:
                state, _ = step_pool(state, PoolEvent(kind="task_done", task_id=tid, now=t))
            _assert_pool_invariants(state)

        assert len(state.completed) == len(tasks), f"seed={seed}: incomplete tasks"
        assert len(state.failed) == 0


def test_micro_pod_sizing_and_shm_layer_ring_refcount(tmp_path: Path) -> None:
    assert min_gpus_for_layer(20.0, 32.0) == 1
    assert min_gpus_for_layer(45.0, 32.0) == 2
    assert min_gpus_for_layer(90.0, 32.0) == 4

    src = tmp_path / "src_layer.bin"
    src.write_bytes(b"x" * 4096)
    ring = ShmLayerRing(tmp_path / "shm", max_slots=2, max_bytes=10_000)
    p0 = ring.stage_layer(0, src, consumers=2)
    p1 = ring.stage_layer(1, src, consumers=1)
    assert p0.exists() and p1.exists()
    assert ring.can_stage(4096) is False

    assert ring.release(0) is False
    assert p0.exists()
    assert ring.release(0) is True
    assert not p0.exists()
    assert ring.can_stage(4096) is True
