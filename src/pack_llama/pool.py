"""FR2: Hardware profiler, pure-reducer All-GPU work-stealing pool, Tail-Split, and /dev/shm ring."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from .specs import GpuInfo, HostProfile

TaskStage = Literal["quant", "polish", "verify", "self_heal", "draft_polish"]
EffectKind = Literal["launch", "donate_gpu", "release_ring_layer", "complete"]


@dataclass(frozen=True, slots=True)
class PoolTask:
    task_id: str
    stage: TaskStage
    bits: float
    est_cost: float
    min_gpus: int = 1
    max_gpus: int = 2
    depends_on: tuple[str, ...] = ()
    prefer_fast_gpu: bool = False


@dataclass(frozen=True, slots=True)
class ActiveJob:
    task: PoolTask
    gpus: tuple[int, ...]
    started_at: float
    progress: float = 0.0


@dataclass(frozen=True, slots=True)
class PoolEffect:
    kind: EffectKind
    task_id: str = ""
    gpus: tuple[int, ...] = ()
    note: str = ""


@dataclass(frozen=True, slots=True)
class PoolEvent:
    kind: Literal["tick", "task_done", "task_failed", "gpu_lost", "progress", "enqueue"]
    now: float = 0.0
    task_id: str = ""
    gpu_id: int = -1
    progress: float = 0.0
    task: PoolTask | None = None


@dataclass(frozen=True, slots=True)
class PoolState:
    gpus: tuple[GpuInfo, ...]
    free_gpus: tuple[int, ...]
    pending: tuple[PoolTask, ...]
    active: dict[str, ActiveJob] = field(default_factory=dict)
    completed: frozenset[str] = frozenset()
    failed: frozenset[str] = frozenset()
    lost_gpus: frozenset[int] = frozenset()

    @property
    def is_done(self) -> bool:
        return not self.pending and not self.active


def _read_numa_node(pci_bdf: str) -> int:
    if not pci_bdf:
        return 0
    norm = pci_bdf.lower()
    if len(norm) == 12 and norm.startswith("00000000:"):
        norm = norm[4:]
    p = Path(f"/sys/bus/pci/devices/{norm}/numa_node")
    try:
        val = int(p.read_text(encoding="utf-8").strip())
        return max(0, val)
    except (OSError, ValueError):
        return 0


def probe_host(work_dir: Path | str = ".") -> HostProfile:
    """Query local NVIDIA GPUs, NUMA affinity, host RAM, /dev/shm, and Xet availability."""
    gpus: list[GpuInfo] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [
                    smi,
                    "--query-gpu=index,name,memory.total,memory.free,compute_cap,pci.bus_id",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
                stderr=subprocess.DEVNULL,
            )
            parsed_gpus: list[GpuInfo] = []
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                idx = int(parts[0])
                name = parts[1]
                vram_gb = round(float(parts[2]) / 1024.0, 2)
                vram_free_gb = round(float(parts[3]) / 1024.0, 2)
                cc = parts[4] if len(parts) >= 5 else ""
                bdf = parts[5] if len(parts) >= 6 else ""
                # Heuristic relative throughput weight refined when micro-benchmark runs on GPU.
                tps = 1.6 if "5090" in name or "b200" in name.lower() else (
                    1.3 if "h100" in name.lower() or "h200" in name.lower() else 1.0
                )
                parsed_gpus.append(
                    GpuInfo(
                        index=idx,
                        name=name,
                        vram_gb=vram_gb,
                        compute_cap=cc,
                        numa_node=_read_numa_node(bdf),
                        pci_bdf=bdf,
                        tile_tps=tps,
                        vram_free_gb=vram_free_gb,
                    )
                )
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if cvd:
                if cvd.lower() in ("none", "-1"):
                    gpus = []
                else:
                    try:
                        vis_ids = [int(tok.strip()) for tok in cvd.split(",") if tok.strip()]
                        by_idx = {g.index: g for g in parsed_gpus}
                        gpus = [
                            replace(by_idx[phys], index=logical)
                            for logical, phys in enumerate(vis_ids)
                            if phys in by_idx
                        ]
                    except ValueError:
                        gpus = parsed_gpus
            else:
                gpus = parsed_gpus
        except (OSError, subprocess.SubprocessError, ValueError):
            # ignore: CPU-only host or nvidia-smi unavailable
            gpus = []

    ram_gb = 0.0
    ram_available_gb = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    ram_gb = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                elif line.startswith("MemAvailable:"):
                    ram_available_gb = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except OSError:
        # ignore: non-Linux host fallback
        ram_gb = 0.0
        ram_available_gb = 0.0
    if ram_available_gb <= 0.0:
        ram_available_gb = ram_gb

    shm_free_gb = 0.0
    if Path("/dev/shm").exists():
        shm_free_gb = round(shutil.disk_usage("/dev/shm").free / (1024.0 ** 3), 2)

    target = Path(work_dir).expanduser()
    while not target.exists() and target != target.parent:
        target = target.parent
    disk_free_gb = round(shutil.disk_usage(target).free / (1024.0 ** 3), 2)

    has_xet = importlib.util.find_spec("hf_xet") is not None
    return HostProfile(
        gpus=tuple(gpus),
        ram_gb=ram_gb,
        shm_free_gb=shm_free_gb,
        disk_free_gb=disk_free_gb,
        has_xet=has_xet,
        ram_available_gb=ram_available_gb,
    )


def min_gpus_for_layer(layer_peak_gb: float, per_gpu_vram_gb: float) -> int:
    """Compute minimum k-GPU micro-pod size when a single layer exceeds 1 GPU's usable VRAM."""
    usable = max(1.0, per_gpu_vram_gb * 0.85)
    if layer_peak_gb <= usable:
        return 1
    k = 1
    while k * usable < layer_peak_gb and k < 8:
        k *= 2
    return k


def build_ladder_tasks(
    bits_list: list[float],
    *,
    polish_bits: set[float] | None = None,
    enable_verify: bool = True,
    enable_draft_polish: bool = False,
    min_gpus_per_rung: int = 1,
    max_gpus_per_rung: int = 2,
) -> tuple[PoolTask, ...]:
    """Create LPT-ordered quant -> polish -> verify -> draft_polish DAG with zero wave barriers."""
    pbits = polish_bits if polish_bits is not None else {b for b in bits_list if b <= 3.0}
    tasks: list[PoolTask] = []
    sorted_bits = sorted(bits_list)
    quant_ids: list[str] = []

    for b in sorted_bits:
        qid = f"quant:{b:.2f}"
        quant_ids.append(qid)
        # Lower bitrates run online capture + selective BCD and are 25-45% heavier than K >= 4.0.
        weight = 1.45 if b <= 2.5 else (1.25 if b <= 3.5 else 0.70)
        tasks.append(
            PoolTask(
                task_id=qid,
                stage="quant",
                bits=b,
                est_cost=weight,
                min_gpus=min_gpus_per_rung,
                max_gpus=max_gpus_per_rung,
                prefer_fast_gpu=(b <= 3.5),
            )
        )
        prev = qid
        if b in pbits:
            pid = f"polish:{b:.2f}"
            tasks.append(
                PoolTask(
                    task_id=pid,
                    stage="polish",
                    bits=b,
                    est_cost=0.45,
                    min_gpus=min_gpus_per_rung,
                    max_gpus=min_gpus_per_rung,
                    depends_on=(prev,),
                    prefer_fast_gpu=True,
                )
            )
            prev = pid
        if enable_verify:
            tasks.append(
                PoolTask(
                    task_id=f"verify:{b:.2f}",
                    stage="verify",
                    bits=b,
                    est_cost=0.15,
                    min_gpus=1,
                    max_gpus=1,
                    depends_on=(prev,),
                    prefer_fast_gpu=False,
                )
            )

    if enable_draft_polish and quant_ids:
        low_deps = tuple(f"quant:{b:.2f}" for b in sorted_bits if b <= 3.0) or (quant_ids[0],)
        tasks.append(
            PoolTask(
                task_id="draft_polish:consensus",
                stage="draft_polish",
                bits=sorted_bits[0],
                est_cost=0.12,
                min_gpus=1,
                max_gpus=1,
                depends_on=low_deps,
                prefer_fast_gpu=False,
            )
        )

    return tuple(tasks)


def init_pool(gpus: tuple[GpuInfo, ...], tasks: tuple[PoolTask, ...]) -> PoolState:
    return PoolState(
        gpus=gpus,
        free_gpus=tuple(g.index for g in gpus),
        pending=tasks,
    )


def _gpu_rank(gpu_map: dict[int, GpuInfo], gid: int, prefer_fast: bool) -> tuple[float, float, int]:
    g = gpu_map[gid]
    if prefer_fast:
        return (-g.tile_tps, -g.vram_gb, gid)
    return (g.tile_tps, g.vram_gb, gid)


def _pick_gpus(
    free: list[int],
    count: int,
    gpu_map: dict[int, GpuInfo],
    prefer_fast: bool,
) -> tuple[tuple[int, ...], list[int]]:
    ordered = sorted(free, key=lambda gid: _gpu_rank(gpu_map, gid, prefer_fast))
    chosen = tuple(ordered[:count])
    chosen_set = set(chosen)
    remaining = [g for g in free if g not in chosen_set]
    return chosen, remaining


def _schedule_ready(state: PoolState, now: float) -> tuple[PoolState, list[PoolEffect]]:
    """Assign free GPUs to ready tasks (LPT) and donate surplus GPUs via Tail-Split."""
    effects: list[PoolEffect] = []
    gpu_map = {g.index: g for g in state.gpus}
    free = list(state.free_gpus)
    pending = list(state.pending)
    active = dict(state.active)

    # Stage priority: finish fast verification/draft tasks or launch heaviest quant tasks first.
    stage_prio = {"self_heal": 0, "draft_polish": 1, "quant": 2, "polish": 3, "verify": 4}
    ready = [t for t in pending if all(dep in state.completed for dep in t.depends_on)]
    ready.sort(key=lambda t: (stage_prio[t.stage], -t.est_cost, t.bits, t.task_id))

    ready_quant_count = sum(1 for t in ready if t.stage == "quant")

    for task in ready:
        if len(free) < task.min_gpus:
            continue
        # When G > R on quant tasks, give surplus GPUs to heaviest (LPT-first) rungs from second 0.
        alloc = task.min_gpus
        if task.stage == "quant" and ready_quant_count > 0 and len(free) > ready_quant_count * task.min_gpus:
            share = (len(free) + ready_quant_count - 1) // ready_quant_count
            alloc = min(task.max_gpus, max(task.min_gpus, share))
            ready_quant_count -= 1
        elif task.stage == "quant":
            ready_quant_count = max(0, ready_quant_count - 1)

        chosen, free = _pick_gpus(free, alloc, gpu_map, task.prefer_fast_gpu)
        active[task.task_id] = ActiveJob(task=task, gpus=chosen, started_at=now)
        pending.remove(task)
        effects.append(PoolEffect(kind="launch", task_id=task.task_id, gpus=chosen, note=task.stage))

    # Tail-Split: when no runnable task can use remaining free GPUs, donate them to slowest active quant.
    still_runnable = any(
        all(dep in state.completed for dep in t.depends_on) and t.min_gpus <= len(free)
        for t in pending
    )
    if free and not still_runnable and active:
        donatable = [
            job for job in active.values()
            if job.task.stage == "quant" and len(job.gpus) < job.task.max_gpus and job.progress < 0.85
        ]
        # Highest remaining work first.
        donatable.sort(key=lambda j: (-(j.task.est_cost * (1.0 - j.progress)), j.task.bits, j.task.task_id))
        for job in donatable:
            while free and len(job.gpus) < job.task.max_gpus:
                chosen, free = _pick_gpus(free, 1, gpu_map, prefer_fast=True)
                new_gpus = job.gpus + chosen
                job = replace(job, gpus=new_gpus)
                active[job.task.task_id] = job
                effects.append(
                    PoolEffect(
                        kind="donate_gpu",
                        task_id=job.task.task_id,
                        gpus=chosen,
                        note=f"tail-split -> {new_gpus}",
                    )
                )

    next_state = replace(state, free_gpus=tuple(free), pending=tuple(pending), active=active)
    if next_state.is_done:
        effects.append(PoolEffect(kind="complete", note="all pool tasks finished"))
    return next_state, effects


def step_pool(state: PoolState, event: PoolEvent) -> tuple[PoolState, list[PoolEffect]]:
    """Pure state-machine transition for deterministic All-GPU scheduling and DST verification."""
    if event.kind == "enqueue" and event.task is not None:
        state = replace(state, pending=state.pending + (event.task,))
        return _schedule_ready(state, event.now)

    if event.kind == "progress":
        job = state.active.get(event.task_id)
        if job is None:
            return state, []
        active = dict(state.active)
        active[event.task_id] = replace(job, progress=min(1.0, max(0.0, event.progress)))
        return replace(state, active=active), []

    if event.kind == "task_done":
        job = state.active.get(event.task_id)
        if job is None:
            return state, []
        active = dict(state.active)
        del active[event.task_id]
        returned = tuple(g for g in job.gpus if g not in state.lost_gpus)
        state = replace(
            state,
            free_gpus=state.free_gpus + returned,
            active=active,
            completed=state.completed | {event.task_id},
        )
        return _schedule_ready(state, event.now)

    if event.kind == "task_failed":
        job = state.active.get(event.task_id)
        if job is None:
            return state, []
        active = dict(state.active)
        del active[event.task_id]
        returned = tuple(g for g in job.gpus if g not in state.lost_gpus)
        # Drop downstream tasks that depended on the failed task.
        failed_set = state.failed | {event.task_id}
        pending = tuple(t for t in state.pending if not (set(t.depends_on) & failed_set))
        state = replace(
            state,
            free_gpus=state.free_gpus + returned,
            active=active,
            pending=pending,
            failed=failed_set,
        )
        return _schedule_ready(state, event.now)

    if event.kind == "gpu_lost":
        lost = state.lost_gpus | {event.gpu_id}
        free = tuple(g for g in state.free_gpus if g != event.gpu_id)
        active = dict(state.active)
        requeued: list[PoolTask] = []
        for tid, job in list(active.items()):
            if event.gpu_id in job.gpus:
                del active[tid]
                surviving = tuple(g for g in job.gpus if g != event.gpu_id and g not in lost)
                free = free + surviving
                requeued.append(job.task)
        state = replace(
            state,
            free_gpus=free,
            active=active,
            pending=tuple(requeued) + state.pending,
            lost_gpus=lost,
        )
        return _schedule_ready(state, event.now)

    return _schedule_ready(state, event.now)


def write_tail_split_manifest(path: Path, donated_gpus: dict[str, list[int]]) -> None:
    """Atomically publish Tail-Split GPU donations for live worker pickup at layer boundaries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(donated_gpus, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class ShmLayerRing:
    """Bounded refcounted /dev/shm layer buffer with POSIX_FADV_DONTNEED page-cache hygiene."""

    def __init__(self, root: Path, max_slots: int = 6, max_bytes: int = 32 * 1024 ** 3) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_slots = max(1, max_slots)
        self.max_bytes = max_bytes
        self._refs: dict[int, int] = {}
        self._sizes: dict[int, int] = {}
        self._paths: dict[int, Path] = {}

    @property
    def active_bytes(self) -> int:
        return sum(self._sizes.values())

    def can_stage(self, nbytes: int) -> bool:
        return len(self._refs) < self.max_slots and (self.active_bytes + nbytes <= self.max_bytes)

    def stage_layer(self, layer_idx: int, src_path: Path, consumers: int) -> Path:
        if consumers <= 0:
            raise ValueError("consumers must be >= 1")
        size = src_path.stat().st_size
        if not self.can_stage(size):
            raise RuntimeError(f"ring full: slots={len(self._refs)}/{self.max_slots}, bytes={self.active_bytes}+{size}")
        dst = self.root / f"layer_{layer_idx:04d}.safetensors"
        fd_src = os.open(src_path, os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd_src, 0, size, os.POSIX_FADV_SEQUENTIAL)
            shutil.copyfile(src_path, dst)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd_src, 0, size, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd_src)
        self._refs[layer_idx] = consumers
        self._sizes[layer_idx] = size
        self._paths[layer_idx] = dst
        return dst

    def release(self, layer_idx: int) -> bool:
        if layer_idx not in self._refs:
            return False
        self._refs[layer_idx] -= 1
        if self._refs[layer_idx] <= 0:
            path = self._paths.pop(layer_idx)
            self._refs.pop(layer_idx, None)
            self._sizes.pop(layer_idx, None)
            if path.exists():
                path.unlink()
            return True
        return False
