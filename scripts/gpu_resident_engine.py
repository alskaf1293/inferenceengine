#!/usr/bin/env python3
"""GPU-resident active-inference bridge experiments.

This script is the first executable step for GPU_RESIDENT_ENGINE_PLAN.md.  It
starts with a deliberately small frozen update packet rather than the full
Walker learner:

    device-owned replay memory
    device-generated replay addresses
    batch64 sequential gradient accumulation
    Adam update state
    target/slow-copy update
    entropy/temperature update state

The claim is packet-level execution parity, not full Walker learning and not a
final ASIC/GDS result.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional GPU benchmark dependency
    triton = None
    tl = None


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "runs" / "gpu_resident" / "packet_parity.json"


@dataclass(frozen=True)
class PacketConfig:
    seed: int = 7
    replay_capacity: int = 1024
    batch_size: int = 64
    fanin: int = 128
    learning_rate: float = 3.0e-4
    entropy_learning_rate: float = 3.0e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-8
    target_rate: float = 0.005
    initial_log_alpha: float = 0.0
    target_entropy: float = -6.0
    tolerance: float = 5.0e-6


@dataclass(frozen=True)
class PacketResult:
    grad_mean_sum: float
    grad_mean_l2: float
    weight_sum: float
    weight_l2: float
    adam_m_sum: float
    adam_v_sum: float
    target_weight_sum: float
    log_alpha: float
    alpha_m: float
    alpha_v: float
    entropy_gradient: float


def _generator(seed: int, device: torch.device) -> torch.Generator:
    gen = torch.Generator(device=device.type)
    gen.manual_seed(seed)
    return gen


def make_initial_state(config: PacketConfig, device: torch.device) -> dict[str, torch.Tensor]:
    gen = _generator(config.seed, device)
    replay_pre = torch.randn(
        config.replay_capacity,
        config.fanin,
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    replay_error = torch.randn(
        config.replay_capacity,
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    replay_log_prob = -torch.rand(
        config.replay_capacity,
        generator=gen,
        device=device,
        dtype=torch.float32,
    ) * 4.0
    weight = torch.randn(config.fanin, generator=gen, device=device, dtype=torch.float32) * 0.02
    target_weight = weight.clone()
    adam_m = torch.zeros(config.fanin, device=device, dtype=torch.float32)
    adam_v = torch.zeros(config.fanin, device=device, dtype=torch.float32)
    alpha_m = torch.zeros((), device=device, dtype=torch.float32)
    alpha_v = torch.zeros((), device=device, dtype=torch.float32)
    log_alpha = torch.tensor(config.initial_log_alpha, device=device, dtype=torch.float32)
    step = torch.ones((), device=device, dtype=torch.float32)
    return {
        "replay_pre": replay_pre,
        "replay_error": replay_error,
        "replay_log_prob": replay_log_prob,
        "weight": weight,
        "target_weight": target_weight,
        "adam_m": adam_m,
        "adam_v": adam_v,
        "alpha_m": alpha_m,
        "alpha_v": alpha_v,
        "log_alpha": log_alpha,
        "step": step,
    }


def device_replay_indices(config: PacketConfig, device: torch.device) -> torch.Tensor:
    # This is the GPU-owned address generator for the first packet milestone.
    gen = _generator(config.seed + 10_003, device)
    return torch.randint(
        low=0,
        high=config.replay_capacity,
        size=(config.batch_size,),
        generator=gen,
        device=device,
        dtype=torch.int64,
    )


def run_packet_update(
    state: dict[str, torch.Tensor],
    indices: torch.Tensor,
    config: PacketConfig,
) -> PacketResult:
    pre = state["replay_pre"].index_select(0, indices)
    error = state["replay_error"].index_select(0, indices)
    log_prob = state["replay_log_prob"].index_select(0, indices)

    grad_acc = torch.zeros_like(state["weight"])
    # Sequential accumulation intentionally mirrors streamed batch64 hardware.
    for k in range(config.batch_size):
        grad_acc = grad_acc + error[k] * pre[k]
    grad_mean = grad_acc / float(config.batch_size)

    step = state["step"]
    beta1 = torch.tensor(config.beta1, device=grad_mean.device, dtype=torch.float32)
    beta2 = torch.tensor(config.beta2, device=grad_mean.device, dtype=torch.float32)
    adam_m = beta1 * state["adam_m"] + (1.0 - beta1) * grad_mean
    adam_v = beta2 * state["adam_v"] + (1.0 - beta2) * grad_mean.square()
    m_hat = adam_m / (1.0 - beta1.pow(step))
    v_hat = adam_v / (1.0 - beta2.pow(step))
    weight = state["weight"] - config.learning_rate * m_hat / (v_hat.sqrt() + config.eps)
    target_weight = (1.0 - config.target_rate) * state["target_weight"] + config.target_rate * weight

    entropy_gradient = -(log_prob + config.target_entropy).mean()
    alpha_m = beta1 * state["alpha_m"] + (1.0 - beta1) * entropy_gradient
    alpha_v = beta2 * state["alpha_v"] + (1.0 - beta2) * entropy_gradient.square()
    alpha_m_hat = alpha_m / (1.0 - beta1.pow(step))
    alpha_v_hat = alpha_v / (1.0 - beta2.pow(step))
    log_alpha = state["log_alpha"] - config.entropy_learning_rate * alpha_m_hat / (
        alpha_v_hat.sqrt() + config.eps
    )

    return PacketResult(
        grad_mean_sum=float(grad_mean.sum().detach().cpu()),
        grad_mean_l2=float(grad_mean.norm().detach().cpu()),
        weight_sum=float(weight.sum().detach().cpu()),
        weight_l2=float(weight.norm().detach().cpu()),
        adam_m_sum=float(adam_m.sum().detach().cpu()),
        adam_v_sum=float(adam_v.sum().detach().cpu()),
        target_weight_sum=float(target_weight.sum().detach().cpu()),
        log_alpha=float(log_alpha.detach().cpu()),
        alpha_m=float(alpha_m.detach().cpu()),
        alpha_v=float(alpha_v.detach().cpu()),
        entropy_gradient=float(entropy_gradient.detach().cpu()),
    )


def max_abs_delta(left: PacketResult, right: PacketResult) -> float:
    return max(abs(getattr(left, field) - getattr(right, field)) for field in left.__dataclass_fields__)


def command_packet_parity(args: argparse.Namespace) -> int:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("packet-parity is intended to test GPU residency; pass --device cuda")

    config = PacketConfig(
        seed=args.seed,
        replay_capacity=args.replay_capacity,
        batch_size=args.batch_size,
        fanin=args.fanin,
        learning_rate=args.learning_rate,
        entropy_learning_rate=args.entropy_learning_rate,
        target_rate=args.target_rate,
        tolerance=args.tolerance,
    )
    if config.batch_size <= 0 or config.replay_capacity < config.batch_size:
        raise SystemExit("replay capacity must be at least batch size")

    started = time.perf_counter()
    gpu_state = make_initial_state(config, device)
    gpu_indices = device_replay_indices(config, device)
    gpu_result = run_packet_update(gpu_state, gpu_indices, config)
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    cpu_state = {name: value.detach().cpu().clone() for name, value in gpu_state.items()}
    cpu_indices = gpu_indices.detach().cpu().clone()
    cpu_result = run_packet_update(cpu_state, cpu_indices, config)

    delta = max_abs_delta(cpu_result, gpu_result)
    report = {
        "format": "gpu_resident_packet_parity_v1",
        "claim_boundary": (
            "One frozen streamed batch update packet with device-owned replay addresses, "
            "batch accumulation, Adam state, target slow-copy state, and entropy state. "
            "This is not full Walker learning and not a persistent kernel claim."
        ),
        "config": asdict(config),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(device),
        "elapsed_ms_including_setup": elapsed_ms,
        "indices_preview": cpu_indices[: min(16, cpu_indices.numel())].tolist(),
        "cpu_result": asdict(cpu_result),
        "gpu_result": asdict(gpu_result),
        "max_abs_delta": delta,
        "passed": bool(delta <= config.tolerance),
        "next_step": (
            "Replace the synthetic local error packet with an exported frozen Walker role packet "
            "from scripts/inference_engine.py, then keep the same parity harness."
        ),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "packet_parity": str(output),
        "passed": report["passed"],
        "max_abs_delta": delta,
        "elapsed_ms_including_setup": elapsed_ms,
    }), flush=True)
    return 0 if report["passed"] else 1



if triton is not None:
    @triton.jit
    def _resident_neuron_kernel(
        activity,
        error,
        bias,
        inputs,
        weights,
        adam_m,
        adam_v,
        target_weights,
        N: tl.constexpr,
        FANIN: tl.constexpr,
        TICKS: tl.constexpr,
        LR: tl.constexpr,
        BETA1: tl.constexpr,
        BETA2: tl.constexpr,
        EPS: tl.constexpr,
        TAU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < N
        y = tl.load(activity + offsets, mask=mask, other=0.0)
        e = tl.load(error + offsets, mask=mask, other=0.0)
        b = tl.load(bias + offsets, mask=mask, other=0.0)

        for _tick in range(0, TICKS):
            pred = b
            for j in range(0, FANIN):
                edge = offsets * FANIN + j
                x = tl.load(inputs + edge, mask=mask, other=0.0)
                w = tl.load(weights + edge, mask=mask, other=0.0)
                pred += w * x
            new_y = 2.0 / (1.0 + tl.exp(-2.0 * pred)) - 1.0
            local_error = new_y - y + 0.125 * e
            for j in range(0, FANIN):
                edge = offsets * FANIN + j
                x = tl.load(inputs + edge, mask=mask, other=0.0)
                w = tl.load(weights + edge, mask=mask, other=0.0)
                m = tl.load(adam_m + edge, mask=mask, other=0.0)
                v = tl.load(adam_v + edge, mask=mask, other=0.0)
                g = local_error * x
                m = BETA1 * m + (1.0 - BETA1) * g
                v = BETA2 * v + (1.0 - BETA2) * g * g
                w = w - LR * m / (tl.sqrt(v) + EPS)
                tw = tl.load(target_weights + edge, mask=mask, other=0.0)
                tw = (1.0 - TAU) * tw + TAU * w
                tl.store(weights + edge, w, mask=mask)
                tl.store(adam_m + edge, m, mask=mask)
                tl.store(adam_v + edge, v, mask=mask)
                tl.store(target_weights + edge, tw, mask=mask)
            e = local_error
            y = new_y
        tl.store(activity + offsets, y, mask=mask)
        tl.store(error + offsets, e, mask=mask)


def _gpu_properties() -> dict[str, int | str]:
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "multi_processor_count": int(props.multi_processor_count),
        "total_memory_bytes": int(props.total_memory),
        "major": int(props.major),
        "minor": int(props.minor),
    }


def _run_resident_case(neurons: int, fanin: int, ticks: int, block: int, repeats: int, seed: int) -> dict[str, float | int | str]:
    if triton is None:
        raise SystemExit("Triton is required for resident-neurons benchmark but is not installed")
    device = torch.device("cuda")
    gen = _generator(seed + neurons + fanin + ticks, device)
    activity = torch.randn(neurons, generator=gen, device=device, dtype=torch.float32) * 0.1
    error = torch.randn(neurons, generator=gen, device=device, dtype=torch.float32) * 0.1
    bias = torch.randn(neurons, generator=gen, device=device, dtype=torch.float32) * 0.01
    inputs = torch.randn(neurons, fanin, generator=gen, device=device, dtype=torch.float32)
    weights = torch.randn(neurons, fanin, generator=gen, device=device, dtype=torch.float32) * 0.02
    adam_m = torch.zeros((neurons, fanin), device=device, dtype=torch.float32)
    adam_v = torch.zeros((neurons, fanin), device=device, dtype=torch.float32)
    target_weights = weights.clone()
    grid = (triton.cdiv(neurons, block),)

    _resident_neuron_kernel[grid](
        activity,
        error,
        bias,
        inputs,
        weights,
        adam_m,
        adam_v,
        target_weights,
        N=neurons,
        FANIN=fanin,
        TICKS=ticks,
        LR=3.0e-4,
        BETA1=0.9,
        BETA2=0.999,
        EPS=1.0e-8,
        TAU=0.005,
        BLOCK=block,
        num_warps=max(1, min(8, block // 32)),
    )
    torch.cuda.synchronize()

    timings = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _resident_neuron_kernel[grid](
            activity,
            error,
            bias,
            inputs,
            weights,
            adam_m,
            adam_v,
            target_weights,
            N=neurons,
            FANIN=fanin,
            TICKS=ticks,
            LR=3.0e-4,
            BETA1=0.9,
            BETA2=0.999,
            EPS=1.0e-8,
            TAU=0.005,
            BLOCK=block,
            num_warps=max(1, min(8, block // 32)),
        )
        end.record()
        torch.cuda.synchronize()
        timings.append(float(start.elapsed_time(end)))

    elapsed_ms = min(timings)
    seconds = elapsed_ms / 1000.0
    neuron_tick_updates = neurons * ticks
    synapse_tick_updates = neurons * fanin * ticks
    state_bytes = (
        activity.numel() + error.numel() + bias.numel()
        + inputs.numel() + weights.numel() + adam_m.numel() + adam_v.numel() + target_weights.numel()
    ) * 4
    return {
        "neurons": int(neurons),
        "fanin": int(fanin),
        "ticks": int(ticks),
        "block": int(block),
        "elapsed_ms_best": elapsed_ms,
        "neuron_tick_updates_per_second": float(neuron_tick_updates / seconds),
        "synapse_tick_updates_per_second": float(synapse_tick_updates / seconds),
        "state_bytes": int(state_bytes),
        "activity_checksum": float(activity.sum().detach().cpu()),
        "weight_checksum": float(weights.sum().detach().cpu()),
    }


def command_resident_neurons(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    neurons_values = [int(value) for value in args.neurons.split(",") if value]
    fanin_values = [int(value) for value in args.fanin.split(",") if value]
    cases = []
    started = time.perf_counter()
    for fanin in fanin_values:
        for neurons in neurons_values:
            case = _run_resident_case(
                neurons=neurons,
                fanin=fanin,
                ticks=args.ticks,
                block=args.block,
                repeats=args.repeats,
                seed=args.seed,
            )
            cases.append(case)
            print(json.dumps({"resident_case": case}), flush=True)
    report = {
        "format": "gpu_resident_neuron_benchmark_v1",
        "claim_boundary": (
            "One logical PC-neuron identity is executed by one Triton/CUDA lane with owned "
            "device-resident state arrays. This measures GPU-local execution scaling. "
            "It does not pin logical neurons forever to named physical CUDA cores, and it "
            "is not a full Walker learner. The future ASIC comparison object is one "
            "physical neuron/tile with a local MAC/update datapath and local synapse state."
        ),
        "gpu": _gpu_properties(),
        "config": {
            "neurons": neurons_values,
            "fanin": fanin_values,
            "ticks": int(args.ticks),
            "block": int(args.block),
            "repeats": int(args.repeats),
            "seed": int(args.seed),
        },
        "cases": cases,
        "elapsed_wall_s": time.perf_counter() - started,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({"resident_neurons": str(output), "cases": len(cases)}), flush=True)
    return 0


def _nearest_case(cases: list[dict[str, object]], neurons: int, fanin: int) -> dict[str, object]:
    def score(case: dict[str, object]) -> tuple[float, float]:
        case_neurons = max(1, int(case["neurons"]))
        case_fanin = max(1, int(case["fanin"]))
        return (
            abs(torch.log(torch.tensor(case_neurons / max(1, neurons), dtype=torch.float64)).item()),
            abs(torch.log(torch.tensor(case_fanin / max(1, fanin), dtype=torch.float64)).item()),
        )
    return min(cases, key=score)


def command_engine_estimate(args: argparse.Namespace) -> int:
    benchmark_path = Path(args.benchmark_json)
    if not benchmark_path.exists():
        raise SystemExit(f"benchmark json not found: {benchmark_path}")
    benchmark = json.loads(benchmark_path.read_text(encoding="ascii"))
    cases = benchmark.get("cases", [])
    if not cases:
        raise SystemExit("benchmark json has no cases")

    neurons = int(args.neurons)
    fanin = int(args.fanin)
    pc_rounds = int(args.pc_rounds)
    batch_size = int(args.batch_size)
    learning_updates_per_tick = float(args.learning_updates_per_tick)
    control_hz = float(args.control_hz)
    control_budget_ms = 1000.0 / control_hz

    inference_synapse_events = neurons * fanin * pc_rounds
    learning_synapse_events = neurons * fanin * batch_size * learning_updates_per_tick
    total_synapse_events = inference_synapse_events + learning_synapse_events

    measured = _nearest_case(cases, neurons, fanin)
    measured_rate = float(measured["synapse_tick_updates_per_second"])
    gpu_proxy_latency_ms = 1000.0 * total_synapse_events / measured_rate
    gpu_headroom = control_budget_ms / gpu_proxy_latency_ms if gpu_proxy_latency_ms > 0.0 else float("inf")

    asic_clock_hz = float(args.asic_clock_mhz) * 1.0e6
    physical_tiles = int(args.asic_physical_tiles) if args.asic_physical_tiles else neurons
    if physical_tiles <= 0:
        raise SystemExit("--asic-physical-tiles must be positive")
    tile_multiplex = neurons / physical_tiles
    forward_cycles = pc_rounds * fanin * int(args.asic_forward_cycles_per_synapse)
    learn_cycles = batch_size * learning_updates_per_tick * fanin * int(args.asic_learn_cycles_per_synapse)
    cycles_per_tile_tick = (forward_cycles + learn_cycles) * tile_multiplex + int(args.asic_tick_overhead_cycles)
    asic_latency_ms = 1000.0 * cycles_per_tile_tick / asic_clock_hz
    asic_headroom = control_budget_ms / asic_latency_ms if asic_latency_ms > 0.0 else float("inf")

    forward_accesses = inference_synapse_events * float(args.local_accesses_per_forward_synapse)
    learn_accesses = learning_synapse_events * float(args.local_accesses_per_learning_synapse)
    local_accesses = forward_accesses + learn_accesses
    macs = total_synapse_events
    asic_energy_j = (
        local_accesses * float(args.local_access_energy_pj)
        + macs * float(args.mac_energy_pj)
    ) * 1.0e-12
    asic_power_w_at_control_hz = asic_energy_j * control_hz

    gpu_global_bytes_per_learning_synapse = float(args.gpu_bytes_per_learning_synapse)
    gpu_global_bytes_per_forward_synapse = float(args.gpu_bytes_per_forward_synapse)
    gpu_traffic_bytes = (
        inference_synapse_events * gpu_global_bytes_per_forward_synapse
        + learning_synapse_events * gpu_global_bytes_per_learning_synapse
    )
    asic_local_bytes = local_accesses * float(args.local_access_bytes)

    report = {
        "format": "gpu_resident_engine_estimate_v1",
        "claim_boundary": (
            "Model-backed estimate for Moravec-style control ticks. GPU numbers are extrapolated "
            "from measured resident-neuron benchmark throughput. ASIC numbers are conditional on "
            "the declared tile clock, cycle, memory-access, and energy assumptions. This is not "
            "silicon proof and not a full Walker behavioral result."
        ),
        "benchmark_json": str(benchmark_path),
        "measured_gpu_case_used": measured,
        "moravec_tick_workload": {
            "neurons": neurons,
            "fanin": fanin,
            "pc_rounds": pc_rounds,
            "batch_size": batch_size,
            "learning_updates_per_tick": learning_updates_per_tick,
            "control_hz": control_hz,
            "control_budget_ms": control_budget_ms,
            "inference_synapse_events": inference_synapse_events,
            "learning_synapse_events": learning_synapse_events,
            "total_synapse_events": total_synapse_events,
        },
        "gpu_proxy": {
            "measured_synapse_tick_updates_per_second": measured_rate,
            "estimated_latency_ms_per_control_tick": gpu_proxy_latency_ms,
            "control_headroom_ratio": gpu_headroom,
            "estimated_global_memory_traffic_bytes_per_tick": gpu_traffic_bytes,
        },
        "asic_model": {
            "clock_mhz": float(args.asic_clock_mhz),
            "physical_tiles": physical_tiles,
            "tile_multiplex_factor": tile_multiplex,
            "forward_cycles_per_synapse": int(args.asic_forward_cycles_per_synapse),
            "learn_cycles_per_synapse": int(args.asic_learn_cycles_per_synapse),
            "tick_overhead_cycles": int(args.asic_tick_overhead_cycles),
            "cycles_per_tile_tick": cycles_per_tile_tick,
            "estimated_latency_ms_per_control_tick": asic_latency_ms,
            "control_headroom_ratio": asic_headroom,
            "local_accesses_per_tick": local_accesses,
            "estimated_local_memory_bytes_per_tick": asic_local_bytes,
            "macs_per_tick": macs,
            "local_access_energy_pj": float(args.local_access_energy_pj),
            "mac_energy_pj": float(args.mac_energy_pj),
            "estimated_energy_j_per_tick": asic_energy_j,
            "estimated_power_w_at_control_hz": asic_power_w_at_control_hz,
        },
        "comparison": {
            "latency_ratio_gpu_proxy_over_asic": (
                gpu_proxy_latency_ms / asic_latency_ms if asic_latency_ms > 0.0 else None
            ),
            "traffic_ratio_gpu_global_over_asic_local_bytes": (
                gpu_traffic_bytes / asic_local_bytes if asic_local_bytes > 0.0 else None
            ),
            "gpu_meets_control_budget": bool(gpu_proxy_latency_ms <= control_budget_ms),
            "asic_model_meets_control_budget": bool(asic_latency_ms <= control_budget_ms),
        },
        "interpretation": (
            "This estimate supports the ASIC hypothesis when the workload is dominated by repeated "
            "local synapse-state access and the declared ASIC tile can keep that state local. The "
            "claim to carry forward is conditional: if the physical tile model closes at these cycle "
            "and energy assumptions, Moravec-style online adaptation has latency/traffic headroom."
        ),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "engine_estimate": str(output),
        "gpu_latency_ms": gpu_proxy_latency_ms,
        "asic_latency_ms": asic_latency_ms,
        "gpu_headroom": gpu_headroom,
        "asic_headroom": asic_headroom,
        "asic_energy_uJ_per_tick": asic_energy_j * 1.0e6,
    }), flush=True)
    return 0


def command_gpu_inner_loop(args: argparse.Namespace) -> int:
    """Run one GPU-owned inner learner loop chunk.

    The CPU launches one Triton kernel for the measured chunk. Inside that launch,
    the GPU executes `ticks` repeated local neuron update steps with owned state.
    This is not the full Walker learner and not a MuJoCo environment loop.
    """
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    case = _run_resident_case(
        neurons=args.neurons,
        fanin=args.fanin,
        ticks=args.ticks,
        block=args.block,
        repeats=args.repeats,
        seed=args.seed,
    )
    report = {
        "format": "gpu_owned_inner_loop_v1",
        "claim_boundary": (
            "One GPU kernel launch executes a multi-tick local learner loop internally. "
            "The CPU launches the chunk and reads the report, but does not schedule each "
            "neuron tick inside the chunk. This is an inner-loop substrate test, not the "
            "full Walker/MuJoCo learner and not a persistent forever-running kernel."
        ),
        "cpu_role": {
            "allowed": ["allocate tensors", "launch benchmark chunk", "read report"],
            "not_done_inside_loop": [
                "per-tick scheduling",
                "per-neuron update",
                "Adam update arithmetic",
                "target slow-copy arithmetic",
            ],
        },
        "gpu_loop": case,
        "next_bridge": (
            "Wrap Walker policy/G/transition tensors into this launch-owned execution shape, "
            "then keep MuJoCo as external observation/action I/O until a GPU-side environment "
            "or hardware sensor boundary exists."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "gpu_inner_loop": str(output),
        "neurons": case["neurons"],
        "fanin": case["fanin"],
        "ticks_inside_launch": case["ticks"],
        "elapsed_ms_best": case["elapsed_ms_best"],
        "neuron_tick_updates_per_second": case["neuron_tick_updates_per_second"],
        "synapse_tick_updates_per_second": case["synapse_tick_updates_per_second"],
    }), flush=True)
    return 0


def _walker_anchor_layers(prefix: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    from stable_baselines3 import SAC
    if not prefix.with_suffix(".zip").exists():
        raise FileNotFoundError(f"missing Walker anchor model: {prefix.with_suffix('.zip')}")
    if not prefix.with_suffix(".transition.pt").exists():
        raise FileNotFoundError(f"missing Walker transition model: {prefix.with_suffix('.transition.pt')}")
    model = SAC.load(prefix.with_suffix(".zip"), device="cpu")
    transition_state = torch.load(prefix.with_suffix(".transition.pt"), map_location="cpu")
    obs_dim = int(model.observation_space.shape[0])
    action_dim = int(model.action_space.shape[0])
    layers: list[dict[str, object]] = []

    def add_layer(role: str, layer: str, weight_shape: tuple[int, int], network: str = "main") -> None:
        out_dim, in_dim = weight_shape
        layers.append({
            "role": role,
            "network": network,
            "layer": layer,
            "logical_neurons": int(out_dim),
            "fanin": int(in_dim),
            "synapses": int(out_dim * in_dim),
        })

    actor_state = model.actor.state_dict()
    add_layer("policy", "latent_pi.0", tuple(actor_state["latent_pi.0.weight"].shape))
    add_layer("policy", "latent_pi.2", tuple(actor_state["latent_pi.2.weight"].shape))
    add_layer("policy", "mu", tuple(actor_state["mu.weight"].shape))

    critic_state = model.critic.state_dict()
    for network in ("qf0", "qf1"):
        add_layer("G", f"{network}.0", tuple(critic_state[f"{network}.0.weight"].shape), network=network)
        add_layer("G", f"{network}.2", tuple(critic_state[f"{network}.2.weight"].shape), network=network)
        add_layer("G", f"{network}.4", tuple(critic_state[f"{network}.4.weight"].shape), network=network)

    add_layer("transition", "net.0", tuple(transition_state["net.0.weight"].shape))
    add_layer("transition", "net.2", tuple(transition_state["net.2.weight"].shape))
    add_layer("transition", "net.4", tuple(transition_state["net.4.weight"].shape))

    meta = {
        "source_prefix": str(prefix),
        "observation_dim": obs_dim,
        "action_dim": action_dim,
        "layer_count": len(layers),
        "logical_neurons_total": sum(int(layer["logical_neurons"]) for layer in layers),
        "synapses_total": sum(int(layer["synapses"]) for layer in layers),
    }
    return meta, layers


def command_walker_topology_gpu(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    anchor_meta, layers = _walker_anchor_layers(prefix)
    sample_parallelism = int(args.sample_parallelism)
    if sample_parallelism < 1:
        raise SystemExit("--sample-parallelism must be positive")
    cases = []
    started = time.perf_counter()
    for idx, layer in enumerate(layers):
        logical_neurons = int(layer["logical_neurons"])
        fanin = int(layer["fanin"])
        execution_lanes = logical_neurons * sample_parallelism
        case = _run_resident_case(
            neurons=execution_lanes,
            fanin=fanin,
            ticks=args.ticks,
            block=args.block,
            repeats=args.repeats,
            seed=args.seed + idx * 1009,
        )
        layer_case = dict(layer)
        layer_case.update({
            "sample_parallelism": sample_parallelism,
            "gpu_execution_lanes": execution_lanes,
            "ticks": int(args.ticks),
            "gpu_case": case,
            "estimated_layer_tick_ms": float(case["elapsed_ms_best"]),
        })
        cases.append(layer_case)
        print(json.dumps({
            "walker_layer_case": {
                "role": layer_case["role"],
                "network": layer_case["network"],
                "layer": layer_case["layer"],
                "logical_neurons": logical_neurons,
                "fanin": fanin,
                "gpu_execution_lanes": execution_lanes,
                "elapsed_ms_best": case["elapsed_ms_best"],
                "synapse_tick_updates_per_second": case["synapse_tick_updates_per_second"],
            }
        }), flush=True)

    serial_layer_ms = sum(float(case["estimated_layer_tick_ms"]) for case in cases)
    by_role: dict[str, dict[str, float | int]] = {}
    for case in cases:
        role = str(case["role"])
        entry = by_role.setdefault(role, {"layers": 0, "serial_ms": 0.0, "logical_neurons": 0, "synapses": 0})
        entry["layers"] = int(entry["layers"]) + 1
        entry["serial_ms"] = float(entry["serial_ms"]) + float(case["estimated_layer_tick_ms"])
        entry["logical_neurons"] = int(entry["logical_neurons"]) + int(case["logical_neurons"])
        entry["synapses"] = int(entry["synapses"]) + int(case["synapses"])

    report = {
        "format": "walker_anchor_gpu_topology_benchmark_v1",
        "claim_boundary": (
            "Loads the accepted Walker anchor topology and benchmarks GPU-local resident-neuron "
            "execution for each real policy/G/transition layer shape. The benchmark uses synthetic "
            "local states with the same layer widths and batch/sample parallelism; it does not yet "
            "execute the actual Walker weights, objectives, replay contents, or MuJoCo loop."
        ),
        "anchor": anchor_meta,
        "gpu": _gpu_properties(),
        "config": {
            "sample_parallelism": sample_parallelism,
            "ticks": int(args.ticks),
            "block": int(args.block),
            "repeats": int(args.repeats),
            "seed": int(args.seed),
        },
        "role_summary": by_role,
        "serial_layer_ms_sum": serial_layer_ms,
        "cases": cases,
        "elapsed_wall_s": time.perf_counter() - started,
        "next_bridge": (
            "Use actual exported Walker tensors/replay batches for these same role/layer shapes, "
            "then compare outputs/update deltas against scripts/inference_engine.py."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_topology_gpu": str(output),
        "layers": len(cases),
        "logical_neurons_total": anchor_meta["logical_neurons_total"],
        "synapses_total": anchor_meta["synapses_total"],
        "serial_layer_ms_sum": serial_layer_ms,
        "sample_parallelism": sample_parallelism,
    }), flush=True)
    return 0


if triton is not None:
    @triton.jit
    def _dense_forward_kernel(
        x,
        w,
        b,
        y,
        B: tl.constexpr,
        IN: tl.constexpr,
        OUT: tl.constexpr,
        ACT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k0 in range(0, IN, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x + rows[:, None] * IN + ks[None, :], mask=(rows[:, None] < B) & (ks[None, :] < IN), other=0.0)
            wv = tl.load(w + cols[None, :] * IN + ks[:, None], mask=(cols[None, :] < OUT) & (ks[:, None] < IN), other=0.0)
            acc += tl.dot(xv, wv, input_precision="ieee")
        bv = tl.load(b + cols, mask=cols < OUT, other=0.0)
        acc += bv[None, :]
        if ACT == 1:
            acc = tl.maximum(acc, 0.0)
        if ACT == 2:
            acc = 2.0 / (1.0 + tl.exp(-2.0 * acc)) - 1.0
        tl.store(y + rows[:, None] * OUT + cols[None, :], acc, mask=(rows[:, None] < B) & (cols[None, :] < OUT))


def _triton_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, *, activation: str) -> torch.Tensor:
    if triton is None:
        raise SystemExit("Triton unavailable")
    if x.ndim != 2 or weight.ndim != 2 or bias.ndim != 1:
        raise ValueError("expected x [B, IN], weight [OUT, IN], bias [OUT]")
    batch, in_dim = x.shape
    out_dim = weight.shape[0]
    if weight.shape[1] != in_dim or bias.shape[0] != out_dim:
        raise ValueError("dense layer shape mismatch")
    y = torch.empty((batch, out_dim), device=x.device, dtype=torch.float32)
    act_code = {"linear": 0, "relu": 1, "tanh": 2}[activation]
    block_m = 16
    block_n = 16
    block_k = 32
    grid = (triton.cdiv(batch, block_m), triton.cdiv(out_dim, block_n))
    _dense_forward_kernel[grid](
        x.contiguous(),
        weight.contiguous(),
        bias.contiguous(),
        y,
        B=batch,
        IN=in_dim,
        OUT=out_dim,
        ACT=act_code,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return y


def _state_tensor(state: dict[str, torch.Tensor], key: str, device: torch.device) -> torch.Tensor:
    return state[key].detach().to(device=device, dtype=torch.float32).contiguous()


def _packet_tensor(packet: np.lib.npyio.NpzFile, key: str, device: torch.device) -> torch.Tensor:
    if key not in packet.files:
        raise KeyError(f"packet missing tensor {key}")
    return torch.as_tensor(packet[key], device=device, dtype=torch.float32).contiguous()


def _packet_layers(
    packet: np.lib.npyio.NpzFile,
    prefix: str,
    names: list[tuple[str, str]],
    device: torch.device,
) -> list[tuple[str, torch.Tensor, torch.Tensor, str]]:
    layers = []
    for layer_name, activation in names:
        base = f"{prefix}__{layer_name.replace('.', '__')}"
        layers.append((
            layer_name,
            _packet_tensor(packet, f"{base}__weight", device),
            _packet_tensor(packet, f"{base}__bias", device),
            activation,
        ))
    return layers






if triton is not None:
    @triton.jit
    def _linear_grad_kernel(
        x,
        dy,
        grad_w,
        grad_b,
        B: tl.constexpr,
        IN: tl.constexpr,
        OUT: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_I: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        outs = tl.program_id(0) * BLOCK_O + tl.arange(0, BLOCK_O)
        ins = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
        acc = tl.zeros((BLOCK_O, BLOCK_I), tl.float32)
        for b0 in range(0, B, BLOCK_B):
            bs = b0 + tl.arange(0, BLOCK_B)
            dyv = tl.load(dy + bs[:, None] * OUT + outs[None, :], mask=(bs[:, None] < B) & (outs[None, :] < OUT), other=0.0)
            xv = tl.load(x + bs[:, None] * IN + ins[None, :], mask=(bs[:, None] < B) & (ins[None, :] < IN), other=0.0)
            acc += tl.dot(tl.trans(dyv), xv, input_precision="ieee")
        tl.store(grad_w + outs[:, None] * IN + ins[None, :], acc, mask=(outs[:, None] < OUT) & (ins[None, :] < IN))

        if tl.program_id(1) == 0:
            bacc = tl.zeros((BLOCK_O,), tl.float32)
            for b0 in range(0, B, BLOCK_B):
                bs = b0 + tl.arange(0, BLOCK_B)
                dyv = tl.load(dy + bs[:, None] * OUT + outs[None, :], mask=(bs[:, None] < B) & (outs[None, :] < OUT), other=0.0)
                bacc += tl.sum(dyv, axis=0)
            tl.store(grad_b + outs, bacc, mask=outs < OUT)


def _triton_linear_grad(x: torch.Tensor, dy: torch.Tensor, *, block_o: int = 16, block_i: int = 16, block_b: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    if triton is None:
        raise SystemExit("Triton unavailable")
    if x.ndim != 2 or dy.ndim != 2:
        raise ValueError("expected x [B, IN] and dy [B, OUT]")
    if x.shape[0] != dy.shape[0]:
        raise ValueError("x and dy batch dimensions must match")
    batch, in_dim = x.shape
    out_dim = dy.shape[1]
    grad_w = torch.empty((out_dim, in_dim), device=x.device, dtype=torch.float32)
    grad_b = torch.empty((out_dim,), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(out_dim, block_o), triton.cdiv(in_dim, block_i))
    _linear_grad_kernel[grid](
        x.contiguous(),
        dy.contiguous(),
        grad_w,
        grad_b,
        B=batch,
        IN=in_dim,
        OUT=out_dim,
        BLOCK_O=block_o,
        BLOCK_I=block_i,
        BLOCK_B=block_b,
        num_warps=4,
    )
    return grad_w, grad_b


if triton is not None:
    @triton.jit
    def _adam_kernel(
        weight,
        grad,
        m,
        v,
        N: tl.constexpr,
        LR,
        BETA1,
        BETA2,
        EPS,
        M_CORRECTION,
        V_CORRECTION,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < N
        wv = tl.load(weight + offsets, mask=mask, other=0.0)
        gv = tl.load(grad + offsets, mask=mask, other=0.0)
        mv = tl.load(m + offsets, mask=mask, other=0.0)
        vv = tl.load(v + offsets, mask=mask, other=0.0)
        mv = BETA1 * mv + (1.0 - BETA1) * gv
        vv = BETA2 * vv + (1.0 - BETA2) * gv * gv
        m_hat = mv / M_CORRECTION
        v_hat = vv / V_CORRECTION
        wv = wv - LR * m_hat / (tl.sqrt(v_hat) + EPS)
        tl.store(weight + offsets, wv, mask=mask)
        tl.store(m + offsets, mv, mask=mask)
        tl.store(v + offsets, vv, mask=mask)


def _triton_adam_update(
    weight: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    step: int,
    block: int = 256,
) -> None:
    if triton is None:
        raise SystemExit("Triton unavailable")
    if not (weight.numel() == grad.numel() == m.numel() == v.numel()):
        raise ValueError("weight, grad, m, and v must have the same number of elements")
    grid = (triton.cdiv(weight.numel(), block),)
    _adam_kernel[grid](
        weight.contiguous(),
        grad.contiguous(),
        m.contiguous(),
        v.contiguous(),
        N=weight.numel(),
        LR=float(lr),
        BETA1=float(beta1),
        BETA2=float(beta2),
        EPS=float(eps),
        M_CORRECTION=float(1.0 - beta1 ** step),
        V_CORRECTION=float(1.0 - beta2 ** step),
        BLOCK=block,
        num_warps=4,
    )


if triton is not None:
    @triton.jit
    def _slowcopy_kernel(
        live,
        target,
        N: tl.constexpr,
        TAU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < N
        live_v = tl.load(live + offsets, mask=mask, other=0.0)
        target_v = tl.load(target + offsets, mask=mask, other=0.0)
        updated = (1.0 - TAU) * target_v + TAU * live_v
        tl.store(target + offsets, updated, mask=mask)


def _triton_slowcopy(live: torch.Tensor, target: torch.Tensor, tau: float, block: int = 256) -> None:
    if triton is None:
        raise SystemExit("Triton unavailable")
    if live.numel() != target.numel():
        raise ValueError("live and target tensors must have same number of elements")
    grid = (triton.cdiv(live.numel(), block),)
    _slowcopy_kernel[grid](
        live.contiguous(),
        target.contiguous(),
        N=live.numel(),
        TAU=float(tau),
        BLOCK=block,
        num_warps=4,
    )

def _torch_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, *, activation: str) -> torch.Tensor:
    y = x @ weight.t() + bias
    if activation == "relu":
        return torch.relu(y)
    if activation == "tanh":
        return torch.tanh(y)
    return y


def _compare_tensor(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    delta = (ref - got).detach().abs()
    return {
        "name": name,
        "shape": list(ref.shape),
        "max_abs_delta": float(delta.max().cpu()) if delta.numel() else 0.0,
        "mean_abs_delta": float(delta.mean().cpu()) if delta.numel() else 0.0,
        "ref_checksum": float(ref.detach().sum().cpu()),
        "gpu_checksum": float(got.detach().sum().cpu()),
    }


def _run_mlp_triton(
    name: str,
    x: torch.Tensor,
    layers: list[tuple[str, torch.Tensor, torch.Tensor, str]],
) -> tuple[torch.Tensor, list[dict[str, object]]]:
    records = []
    current_ref = x
    current_gpu = x
    for layer_name, weight, bias, activation in layers:
        ref = _torch_linear(current_ref, weight, bias, activation=activation)
        gpu = _triton_linear(current_gpu, weight, bias, activation=activation)
        torch.cuda.synchronize()
        records.append(_compare_tensor(f"{name}.{layer_name}", ref, gpu))
        current_ref = ref
        current_gpu = gpu
    records.append(_compare_tensor(f"{name}.final", current_ref, current_gpu))
    return current_gpu, records


def command_walker_forward_gpu(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    transition_pt = prefix.with_suffix(".transition.pt")
    if not model_zip.exists() or not transition_pt.exists():
        raise SystemExit(f"missing Walker anchor artifacts for prefix {prefix}")
    device = torch.device("cuda")
    model = SAC.load(model_zip, device="cpu")
    actor_state = model.actor.state_dict()
    critic_state = model.critic.state_dict()
    transition_state = torch.load(transition_pt, map_location="cpu")
    obs_dim = int(model.observation_space.shape[0])
    action_dim = int(model.action_space.shape[0])
    gen = _generator(args.seed, device)
    observations = torch.randn(args.batch_size, obs_dim, generator=gen, device=device, dtype=torch.float32)
    actions = torch.tanh(torch.randn(args.batch_size, action_dim, generator=gen, device=device, dtype=torch.float32))
    obs_actions = torch.cat([observations, actions], dim=1)

    policy_layers = [
        ("latent_pi.0", _state_tensor(actor_state, "latent_pi.0.weight", device), _state_tensor(actor_state, "latent_pi.0.bias", device), "relu"),
        ("latent_pi.2", _state_tensor(actor_state, "latent_pi.2.weight", device), _state_tensor(actor_state, "latent_pi.2.bias", device), "relu"),
        ("mu", _state_tensor(actor_state, "mu.weight", device), _state_tensor(actor_state, "mu.bias", device), "tanh"),
    ]
    transition_layers = [
        ("net.0", _state_tensor(transition_state, "net.0.weight", device), _state_tensor(transition_state, "net.0.bias", device), "relu"),
        ("net.2", _state_tensor(transition_state, "net.2.weight", device), _state_tensor(transition_state, "net.2.bias", device), "relu"),
        ("net.4", _state_tensor(transition_state, "net.4.weight", device), _state_tensor(transition_state, "net.4.bias", device), "linear"),
    ]
    records = []
    _, policy_records = _run_mlp_triton("policy", observations, policy_layers)
    records.extend(policy_records)
    for q_name in ("qf0", "qf1"):
        q_layers = [
            (f"{q_name}.0", _state_tensor(critic_state, f"{q_name}.0.weight", device), _state_tensor(critic_state, f"{q_name}.0.bias", device), "relu"),
            (f"{q_name}.2", _state_tensor(critic_state, f"{q_name}.2.weight", device), _state_tensor(critic_state, f"{q_name}.2.bias", device), "relu"),
            (f"{q_name}.4", _state_tensor(critic_state, f"{q_name}.4.weight", device), _state_tensor(critic_state, f"{q_name}.4.bias", device), "linear"),
        ]
        _, q_records = _run_mlp_triton(f"G.{q_name}", obs_actions, q_layers)
        records.extend(q_records)
    _, transition_records = _run_mlp_triton("transition", obs_actions, transition_layers)
    records.extend(transition_records)

    max_delta = max(float(record["max_abs_delta"]) for record in records)
    mean_delta = sum(float(record["mean_abs_delta"]) for record in records) / len(records)
    report = {
        "format": "walker_anchor_triton_forward_parity_v1",
        "claim_boundary": (
            "Runs actual accepted Walker policy/G/transition weights through GPU-side Triton dense "
            "forward kernels and compares with PyTorch on the same synthetic batch. This uses real "
            "Walker tensors but not real replay samples, not training objectives, and not the MuJoCo loop."
        ),
        "source_prefix": str(prefix),
        "batch_size": int(args.batch_size),
        "observation_dim": obs_dim,
        "action_dim": action_dim,
        "device": str(device),
        "gpu": _gpu_properties(),
        "tolerance": float(args.tolerance),
        "max_abs_delta": max_delta,
        "mean_abs_delta": mean_delta,
        "passed": bool(max_delta <= args.tolerance),
        "records": records,
        "next_bridge": "Run the same Triton forward path on exported real replay batches, then add explicit backward/local update parity.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_forward_gpu": str(output),
        "passed": report["passed"],
        "max_abs_delta": max_delta,
        "mean_abs_delta": mean_delta,
        "batch_size": int(args.batch_size),
    }), flush=True)
    return 0 if report["passed"] else 1

def _compare_scalar(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    ref_value = float(ref.detach().cpu())
    got_value = float(got.detach().cpu())
    return {
        "name": name,
        "shape": [],
        "max_abs_delta": abs(ref_value - got_value),
        "mean_abs_delta": abs(ref_value - got_value),
        "ref_checksum": ref_value,
        "gpu_checksum": got_value,
    }


def command_walker_update_gpu(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")

    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        meta = json.loads(str(packet["meta_json"]))
        observations = _packet_tensor(packet, "replay_batch__observations", device)
        actions = _packet_tensor(packet, "replay_batch__actions", device)
        rewards = _packet_tensor(packet, "replay_batch__rewards", device)
        next_observations = _packet_tensor(packet, "replay_batch__next_observations", device)
        dones = _packet_tensor(packet, "replay_batch__dones", device)
        obs_actions = torch.cat([observations, actions], dim=1)

        policy_mu_layers = _packet_layers(
            packet,
            "before__actor",
            [("latent_pi.0", "relu"), ("latent_pi.2", "relu"), ("mu", "tanh")],
            device,
        )
        policy_log_std_layers = _packet_layers(
            packet,
            "before__actor",
            [("latent_pi.0", "relu"), ("latent_pi.2", "relu"), ("log_std", "linear")],
            device,
        )
        transition_layers = _packet_layers(
            packet,
            "before__transition",
            [("net.0", "relu"), ("net.2", "relu"), ("net.4", "linear")],
            device,
        )

        records = []
        _, policy_records = _run_mlp_triton("packet.policy_mu_tanh", observations, policy_mu_layers)
        records.extend(policy_records)
        next_policy_action, next_policy_records = _run_mlp_triton("packet.next_policy_mu_tanh", next_observations, policy_mu_layers)
        records.extend(next_policy_records)
        _, log_std_records = _run_mlp_triton("packet.policy_log_std", observations, policy_log_std_layers)
        records.extend(log_std_records)

        predicted_next, transition_records = _run_mlp_triton("packet.transition", obs_actions, transition_layers)
        records.extend(transition_records)
        transition_ref = _torch_linear(
            _torch_linear(
                _torch_linear(
                    obs_actions,
                    transition_layers[0][1],
                    transition_layers[0][2],
                    activation="relu",
                ),
                transition_layers[1][1],
                transition_layers[1][2],
                activation="relu",
            ),
            transition_layers[2][1],
            transition_layers[2][2],
            activation="linear",
        )
        transition_loss_ref = torch.nn.functional.mse_loss(transition_ref, next_observations)
        transition_loss_gpu = torch.nn.functional.mse_loss(predicted_next, next_observations)
        records.append(_compare_scalar("packet.transition_mse_loss", transition_loss_ref, transition_loss_gpu))

        for q_name in ("qf0", "qf1"):
            q_layers = _packet_layers(
                packet,
                f"before__critic__{q_name}",
                [("0", "relu"), ("2", "relu"), ("4", "linear")],
                device,
            )
            _, q_records = _run_mlp_triton(f"packet.G.{q_name}", obs_actions, q_layers)
            records.extend(q_records)

            target_layers = _packet_layers(
                packet,
                f"before__critic_target__{q_name}",
                [("0", "relu"), ("2", "relu"), ("4", "linear")],
                device,
            )
            target_input = torch.cat([next_observations, next_policy_action], dim=1)
            _, target_records = _run_mlp_triton(f"packet.target_G.{q_name}", target_input, target_layers)
            records.extend(target_records)

        max_delta = max(float(record["max_abs_delta"]) for record in records)
        mean_delta = sum(float(record["mean_abs_delta"]) for record in records) / len(records)
        report = {
            "format": "walker_packet_gpu_forward_objective_bridge_v1",
            "claim_boundary": (
                "Consumes one real exported Walker forced-update packet and runs the before-update "
                "policy, log-std head, transition, current G, and target-G forward/objective tensors "
                "through Triton GPU kernels, compared against PyTorch tensor equations on the same "
                "real replay batch. This does not yet compute autograd gradients, Adam updates, "
                "target slow-copy updates, entropy optimizer updates, stochastic policy samples, or "
                "the full MuJoCo learner loop."
            ),
            "packet": str(packet_path),
            "packet_format": meta.get("format"),
            "software_packet_passed": bool(meta.get("passed")),
            "software_before_hash": meta.get("before_hash"),
            "software_after_hash": meta.get("after_hash"),
            "batch_size": int(observations.shape[0]),
            "observation_dim": int(observations.shape[1]),
            "action_dim": int(actions.shape[1]),
            "device": str(device),
            "gpu": _gpu_properties(),
            "tolerance": float(args.tolerance),
            "replay_checksums": {
                "observations": float(observations.sum().detach().cpu()),
                "actions": float(actions.sum().detach().cpu()),
                "rewards": float(rewards.sum().detach().cpu()),
                "next_observations": float(next_observations.sum().detach().cpu()),
                "dones": float(dones.sum().detach().cpu()),
            },
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance),
            "records": records,
            "next_bridge": (
                "Add explicit GPU loss-gradient/update parity for this same packet: transition update, "
                "entropy update, critic update, actor update, target slow-copy, and after-state hash."
            ),
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_update_gpu": str(output),
        "passed": report["passed"],
        "max_abs_delta": max_delta,
        "mean_abs_delta": mean_delta,
        "batch_size": report["batch_size"],
        "packet": str(packet_path),
    }), flush=True)
    return 0 if report["passed"] else 1


def _run_mlp_gpu_only(
    x: torch.Tensor,
    layers: list[tuple[str, torch.Tensor, torch.Tensor, str]],
) -> torch.Tensor:
    current = x
    for _layer_name, weight, bias, activation in layers:
        current = _triton_linear(current, weight, bias, activation=activation)
    return current


def command_walker_device_loop(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    transition_pt = prefix.with_suffix(".transition.pt")
    if not model_zip.exists() or not transition_pt.exists():
        raise SystemExit(f"missing Walker anchor artifacts for prefix {prefix}")
    if args.replay_capacity < args.batch_size:
        raise SystemExit("--replay-capacity must be at least --batch-size")

    device = torch.device("cuda")
    model = SAC.load(model_zip, device="cpu")
    actor_state = model.actor.state_dict()
    critic_state = model.critic.state_dict()
    transition_state = torch.load(transition_pt, map_location="cpu")
    obs_dim = int(model.observation_space.shape[0])
    action_dim = int(model.action_space.shape[0])
    gen = _generator(args.seed, device)

    policy_layers = [
        ("latent_pi.0", _state_tensor(actor_state, "latent_pi.0.weight", device), _state_tensor(actor_state, "latent_pi.0.bias", device), "relu"),
        ("latent_pi.2", _state_tensor(actor_state, "latent_pi.2.weight", device), _state_tensor(actor_state, "latent_pi.2.bias", device), "relu"),
        ("mu", _state_tensor(actor_state, "mu.weight", device), _state_tensor(actor_state, "mu.bias", device), "tanh"),
    ]
    transition_layers = [
        ("net.0", _state_tensor(transition_state, "net.0.weight", device), _state_tensor(transition_state, "net.0.bias", device), "relu"),
        ("net.2", _state_tensor(transition_state, "net.2.weight", device), _state_tensor(transition_state, "net.2.bias", device), "relu"),
        ("net.4", _state_tensor(transition_state, "net.4.weight", device), _state_tensor(transition_state, "net.4.bias", device), "linear"),
    ]
    q_layers_by_name = {}
    target_layers_by_name = {}
    for q_name in ("qf0", "qf1"):
        q_layers_by_name[q_name] = [
            (f"{q_name}.0", _state_tensor(critic_state, f"{q_name}.0.weight", device), _state_tensor(critic_state, f"{q_name}.0.bias", device), "relu"),
            (f"{q_name}.2", _state_tensor(critic_state, f"{q_name}.2.weight", device), _state_tensor(critic_state, f"{q_name}.2.bias", device), "relu"),
            (f"{q_name}.4", _state_tensor(critic_state, f"{q_name}.4.weight", device), _state_tensor(critic_state, f"{q_name}.4.bias", device), "linear"),
        ]
        target_layers_by_name[q_name] = q_layers_by_name[q_name]

    replay_obs = torch.randn(args.replay_capacity, obs_dim, generator=gen, device=device, dtype=torch.float32)
    replay_actions = torch.tanh(torch.randn(args.replay_capacity, action_dim, generator=gen, device=device, dtype=torch.float32))
    replay_rewards = torch.randn(args.replay_capacity, 1, generator=gen, device=device, dtype=torch.float32) * 0.01
    replay_next_obs = torch.randn(args.replay_capacity, obs_dim, generator=gen, device=device, dtype=torch.float32)
    replay_dones = torch.zeros(args.replay_capacity, 1, device=device, dtype=torch.float32)
    obs = torch.randn(1, obs_dim, generator=gen, device=device, dtype=torch.float32)
    write_index = 0

    def tick_body(tick: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal obs, write_index
        action = _run_mlp_gpu_only(obs, policy_layers)
        next_obs = torch.tanh(obs + 0.01 * torch.randn(1, obs_dim, generator=gen, device=device, dtype=torch.float32))
        reward = -action.square().mean(dim=1, keepdim=True)
        replay_obs[write_index:write_index + 1].copy_(obs)
        replay_actions[write_index:write_index + 1].copy_(action)
        replay_rewards[write_index:write_index + 1].copy_(reward)
        replay_next_obs[write_index:write_index + 1].copy_(next_obs)
        replay_dones[write_index:write_index + 1].zero_()
        write_index = (write_index + 1) % args.replay_capacity

        indices = torch.randint(0, args.replay_capacity, (args.batch_size,), generator=gen, device=device)
        batch_obs = replay_obs.index_select(0, indices)
        batch_actions = replay_actions.index_select(0, indices)
        batch_next_obs = replay_next_obs.index_select(0, indices)
        obs_actions = torch.cat([batch_obs, batch_actions], dim=1)
        predicted_next = _run_mlp_gpu_only(obs_actions, transition_layers)
        transition_loss = torch.nn.functional.mse_loss(predicted_next, batch_next_obs)
        q0 = _run_mlp_gpu_only(obs_actions, q_layers_by_name["qf0"])
        q1 = _run_mlp_gpu_only(obs_actions, q_layers_by_name["qf1"])
        next_action = _run_mlp_gpu_only(batch_next_obs, policy_layers)
        target_in = torch.cat([batch_next_obs, next_action], dim=1)
        target_q0 = _run_mlp_gpu_only(target_in, target_layers_by_name["qf0"])
        target_q1 = _run_mlp_gpu_only(target_in, target_layers_by_name["qf1"])
        # Small device-owned scalar state update, standing in for optimizer/precision bookkeeping.
        synthetic_update_signal = transition_loss + q0.mean() + q1.mean() + torch.minimum(target_q0, target_q1).mean()
        obs = next_obs
        return action, transition_loss, synthetic_update_signal, indices.float().mean()

    for tick in range(args.warmup_ticks):
        tick_body(tick)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    last_action = last_loss = last_signal = last_index_mean = None
    for tick in range(args.ticks):
        last_action, last_loss, last_signal, last_index_mean = tick_body(tick)
    end.record()
    torch.cuda.synchronize(device)
    elapsed_ms = float(start.elapsed_time(end))

    if last_action is None or last_loss is None or last_signal is None or last_index_mean is None:
        raise SystemExit("--ticks must be positive")
    control_ticks_per_second = args.ticks / (elapsed_ms / 1000.0)
    ms_per_control_tick = elapsed_ms / args.ticks
    forward_passes_per_tick = 1 + 1 + 2 + 1 + 2
    layer_launches_per_tick = 3 + 3 + 6 + 3 + 6
    batch64_network_examples_per_tick = args.batch_size * 6 + 1
    report = {
        "format": "walker_gpu_device_loop_benchmark_v1",
        "claim_boundary": (
            "Walker-shaped GPU execution benchmark using accepted policy/G/transition weights, "
            "device-owned synthetic observation stream, device replay tensors, device replay sampling, "
            "policy action, transition forward, current-G forward, and target-G forward phases. "
            "This is not exact Walker learning, not MuJoCo, not autograd/update parity, and not a "
            "persistent kernel. The CPU launches the benchmark and the per-tick Python loop still "
            "orders GPU kernels; the measured adaptive state and replay tensors live on device."
        ),
        "source_prefix": str(prefix),
        "gpu": _gpu_properties(),
        "config": {
            "ticks": int(args.ticks),
            "warmup_ticks": int(args.warmup_ticks),
            "batch_size": int(args.batch_size),
            "replay_capacity": int(args.replay_capacity),
            "seed": int(args.seed),
            "observation_dim": obs_dim,
            "action_dim": action_dim,
        },
        "measured": {
            "elapsed_ms": elapsed_ms,
            "ms_per_control_tick": ms_per_control_tick,
            "control_ticks_per_second": control_ticks_per_second,
            "forward_passes_per_tick": forward_passes_per_tick,
            "triton_layer_launches_per_tick": layer_launches_per_tick,
            "batch64_network_examples_per_tick": batch64_network_examples_per_tick,
        },
        "checksums": {
            "last_action_sum": float(last_action.sum().detach().cpu()),
            "last_transition_loss": float(last_loss.detach().cpu()),
            "last_update_signal": float(last_signal.detach().cpu()),
            "last_replay_index_mean": float(last_index_mean.detach().cpu()),
            "replay_obs_sum": float(replay_obs.sum().detach().cpu()),
            "replay_actions_sum": float(replay_actions.sum().detach().cpu()),
        },
        "next_bridge": (
            "Move the per-tick phase ordering into a CUDA graph or persistent kernel, then replace "
            "synthetic observations/rewards with MuJoCo I/O and add exact update kernels."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_device_loop": str(output),
        "elapsed_ms": elapsed_ms,
        "ms_per_control_tick": ms_per_control_tick,
        "control_ticks_per_second": control_ticks_per_second,
        "ticks": int(args.ticks),
        "batch_size": int(args.batch_size),
    }), flush=True)
    return 0


def command_walker_cuda_graph(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    transition_pt = prefix.with_suffix(".transition.pt")
    if not model_zip.exists() or not transition_pt.exists():
        raise SystemExit(f"missing Walker anchor artifacts for prefix {prefix}")
    if args.replay_capacity < args.batch_size:
        raise SystemExit("--replay-capacity must be at least --batch-size")

    device = torch.device("cuda")
    model = SAC.load(model_zip, device="cpu")
    actor_state = model.actor.state_dict()
    critic_state = model.critic.state_dict()
    transition_state = torch.load(transition_pt, map_location="cpu")
    obs_dim = int(model.observation_space.shape[0])
    action_dim = int(model.action_space.shape[0])
    gen = _generator(args.seed, device)

    policy_layers = [
        ("latent_pi.0", _state_tensor(actor_state, "latent_pi.0.weight", device), _state_tensor(actor_state, "latent_pi.0.bias", device), "relu"),
        ("latent_pi.2", _state_tensor(actor_state, "latent_pi.2.weight", device), _state_tensor(actor_state, "latent_pi.2.bias", device), "relu"),
        ("mu", _state_tensor(actor_state, "mu.weight", device), _state_tensor(actor_state, "mu.bias", device), "tanh"),
    ]
    transition_layers = [
        ("net.0", _state_tensor(transition_state, "net.0.weight", device), _state_tensor(transition_state, "net.0.bias", device), "relu"),
        ("net.2", _state_tensor(transition_state, "net.2.weight", device), _state_tensor(transition_state, "net.2.bias", device), "relu"),
        ("net.4", _state_tensor(transition_state, "net.4.weight", device), _state_tensor(transition_state, "net.4.bias", device), "linear"),
    ]
    q_layers_by_name = {}
    for q_name in ("qf0", "qf1"):
        q_layers_by_name[q_name] = [
            (f"{q_name}.0", _state_tensor(critic_state, f"{q_name}.0.weight", device), _state_tensor(critic_state, f"{q_name}.0.bias", device), "relu"),
            (f"{q_name}.2", _state_tensor(critic_state, f"{q_name}.2.weight", device), _state_tensor(critic_state, f"{q_name}.2.bias", device), "relu"),
            (f"{q_name}.4", _state_tensor(critic_state, f"{q_name}.4.weight", device), _state_tensor(critic_state, f"{q_name}.4.bias", device), "linear"),
        ]

    obs = torch.randn(1, obs_dim, generator=gen, device=device, dtype=torch.float32)
    replay_obs = torch.randn(args.replay_capacity, obs_dim, generator=gen, device=device, dtype=torch.float32)
    replay_actions = torch.tanh(torch.randn(args.replay_capacity, action_dim, generator=gen, device=device, dtype=torch.float32))
    replay_next_obs = torch.randn(args.replay_capacity, obs_dim, generator=gen, device=device, dtype=torch.float32)
    indices = torch.randint(0, args.replay_capacity, (args.batch_size,), generator=gen, device=device)
    signal_out = torch.zeros((), device=device, dtype=torch.float32)
    action_out = torch.empty(1, action_dim, device=device, dtype=torch.float32)

    def graph_step() -> None:
        action = _run_mlp_gpu_only(obs, policy_layers)
        batch_obs = replay_obs.index_select(0, indices)
        batch_actions = replay_actions.index_select(0, indices)
        batch_next_obs = replay_next_obs.index_select(0, indices)
        obs_actions = torch.cat([batch_obs, batch_actions], dim=1)
        predicted_next = _run_mlp_gpu_only(obs_actions, transition_layers)
        transition_loss = torch.nn.functional.mse_loss(predicted_next, batch_next_obs)
        q0 = _run_mlp_gpu_only(obs_actions, q_layers_by_name["qf0"])
        q1 = _run_mlp_gpu_only(obs_actions, q_layers_by_name["qf1"])
        next_action = _run_mlp_gpu_only(batch_next_obs, policy_layers)
        target_input = torch.cat([batch_next_obs, next_action], dim=1)
        target_q0 = _run_mlp_gpu_only(target_input, q_layers_by_name["qf0"])
        target_q1 = _run_mlp_gpu_only(target_input, q_layers_by_name["qf1"])
        signal = transition_loss + q0.mean() + q1.mean() + torch.minimum(target_q0, target_q1).mean()
        action_out.copy_(action)
        signal_out.copy_(signal)

    for _ in range(args.warmup_replays):
        graph_step()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_step()
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize(device)
    elapsed_ms = float(start.elapsed_time(end))
    ms_per_replay = elapsed_ms / args.replays
    replays_per_second = args.replays / (elapsed_ms / 1000.0)

    report = {
        "format": "walker_cuda_graph_phase_benchmark_v1",
        "claim_boundary": (
            "Captures one static Walker-shaped policy/replay/transition/G/target-G phase packet "
            "as a CUDA Graph and replays it many times. This measures reduced CPU launch/phase "
            "ordering overhead for accepted Walker weights and device replay tensors. It is not "
            "MuJoCo I/O, exact learning, changing observations, stochastic policy sampling, or a "
            "persistent kernel."
        ),
        "source_prefix": str(prefix),
        "gpu": _gpu_properties(),
        "config": {
            "replays": int(args.replays),
            "warmup_replays": int(args.warmup_replays),
            "batch_size": int(args.batch_size),
            "replay_capacity": int(args.replay_capacity),
            "seed": int(args.seed),
            "observation_dim": obs_dim,
            "action_dim": action_dim,
        },
        "measured": {
            "elapsed_ms": elapsed_ms,
            "ms_per_graph_replay": ms_per_replay,
            "graph_replays_per_second": replays_per_second,
            "forward_passes_per_replay": 7,
            "captured_triton_layer_launches_per_replay": 21,
        },
        "checksums": {
            "action_sum": float(action_out.sum().detach().cpu()),
            "signal": float(signal_out.detach().cpu()),
            "indices_mean": float(indices.float().mean().detach().cpu()),
        },
        "next_bridge": (
            "Use a small ring of graph slots or a persistent kernel so observations/actions can change "
            "each tick while keeping low host overhead, then connect MuJoCo I/O."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_cuda_graph": str(output),
        "elapsed_ms": elapsed_ms,
        "ms_per_graph_replay": ms_per_replay,
        "graph_replays_per_second": replays_per_second,
        "replays": int(args.replays),
        "batch_size": int(args.batch_size),
    }), flush=True)
    return 0


def command_walker_mujoco_io(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    import gymnasium as gym
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    transition_pt = prefix.with_suffix(".transition.pt")
    if not model_zip.exists() or not transition_pt.exists():
        raise SystemExit(f"missing Walker anchor artifacts for prefix {prefix}")
    if args.replay_capacity < args.batch_size:
        raise SystemExit("--replay-capacity must be at least --batch-size")

    device = torch.device("cuda")
    model = SAC.load(model_zip, device="cpu")
    actor_state = model.actor.state_dict()
    critic_state = model.critic.state_dict()
    transition_state = torch.load(transition_pt, map_location="cpu")
    env = gym.make(args.env_id)
    obs_np, _ = env.reset(seed=args.seed)
    obs_dim = int(obs_np.shape[0])
    action_dim = int(env.action_space.shape[0])
    gen = _generator(args.seed, device)

    policy_layers = [
        ("latent_pi.0", _state_tensor(actor_state, "latent_pi.0.weight", device), _state_tensor(actor_state, "latent_pi.0.bias", device), "relu"),
        ("latent_pi.2", _state_tensor(actor_state, "latent_pi.2.weight", device), _state_tensor(actor_state, "latent_pi.2.bias", device), "relu"),
        ("mu", _state_tensor(actor_state, "mu.weight", device), _state_tensor(actor_state, "mu.bias", device), "tanh"),
    ]
    transition_layers = [
        ("net.0", _state_tensor(transition_state, "net.0.weight", device), _state_tensor(transition_state, "net.0.bias", device), "relu"),
        ("net.2", _state_tensor(transition_state, "net.2.weight", device), _state_tensor(transition_state, "net.2.bias", device), "relu"),
        ("net.4", _state_tensor(transition_state, "net.4.weight", device), _state_tensor(transition_state, "net.4.bias", device), "linear"),
    ]
    q_layers_by_name = {}
    for q_name in ("qf0", "qf1"):
        q_layers_by_name[q_name] = [
            (f"{q_name}.0", _state_tensor(critic_state, f"{q_name}.0.weight", device), _state_tensor(critic_state, f"{q_name}.0.bias", device), "relu"),
            (f"{q_name}.2", _state_tensor(critic_state, f"{q_name}.2.weight", device), _state_tensor(critic_state, f"{q_name}.2.bias", device), "relu"),
            (f"{q_name}.4", _state_tensor(critic_state, f"{q_name}.4.weight", device), _state_tensor(critic_state, f"{q_name}.4.bias", device), "linear"),
        ]

    replay_obs = torch.zeros(args.replay_capacity, obs_dim, device=device, dtype=torch.float32)
    replay_actions = torch.zeros(args.replay_capacity, action_dim, device=device, dtype=torch.float32)
    replay_rewards = torch.zeros(args.replay_capacity, 1, device=device, dtype=torch.float32)
    replay_next_obs = torch.zeros(args.replay_capacity, obs_dim, device=device, dtype=torch.float32)
    replay_dones = torch.zeros(args.replay_capacity, 1, device=device, dtype=torch.float32)
    obs_dev = torch.empty(1, obs_dim, device=device, dtype=torch.float32)
    reward_dev = torch.empty(1, 1, device=device, dtype=torch.float32)
    done_dev = torch.empty(1, 1, device=device, dtype=torch.float32)
    write_index = 0
    filled = 0
    episode_returns: list[float] = []
    episode_return = 0.0
    gpu_phase_ms = 0.0
    env_step_ms = 0.0
    total_return = 0.0
    last_transition_loss = torch.zeros((), device=device)
    last_q_signal = torch.zeros((), device=device)

    started = time.perf_counter()
    for step in range(args.steps):
        obs_dev.copy_(torch.as_tensor(obs_np, device=device, dtype=torch.float32).view(1, obs_dim))
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        gpu_start.record()
        action_dev = _run_mlp_gpu_only(obs_dev, policy_layers)
        gpu_end.record()
        torch.cuda.synchronize(device)
        gpu_phase_ms += float(gpu_start.elapsed_time(gpu_end))

        env_start = time.perf_counter()
        next_obs_np, reward, terminated, truncated, _ = env.step(action_dev.detach().cpu().numpy()[0])
        env_step_ms += (time.perf_counter() - env_start) * 1000.0
        done = bool(terminated or truncated)
        episode_return += float(reward)
        total_return += float(reward)

        next_obs_dev = torch.as_tensor(next_obs_np, device=device, dtype=torch.float32).view(1, obs_dim)
        reward_dev.fill_(float(reward))
        done_dev.fill_(1.0 if done else 0.0)
        replay_obs[write_index:write_index + 1].copy_(obs_dev)
        replay_actions[write_index:write_index + 1].copy_(action_dev)
        replay_rewards[write_index:write_index + 1].copy_(reward_dev)
        replay_next_obs[write_index:write_index + 1].copy_(next_obs_dev)
        replay_dones[write_index:write_index + 1].copy_(done_dev)
        write_index = (write_index + 1) % args.replay_capacity
        filled = min(args.replay_capacity, filled + 1)

        if filled >= args.batch_size:
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record()
            indices = torch.randint(0, filled, (args.batch_size,), generator=gen, device=device)
            batch_obs = replay_obs.index_select(0, indices)
            batch_actions = replay_actions.index_select(0, indices)
            batch_next_obs = replay_next_obs.index_select(0, indices)
            obs_actions = torch.cat([batch_obs, batch_actions], dim=1)
            predicted_next = _run_mlp_gpu_only(obs_actions, transition_layers)
            last_transition_loss = torch.nn.functional.mse_loss(predicted_next, batch_next_obs)
            q0 = _run_mlp_gpu_only(obs_actions, q_layers_by_name["qf0"])
            q1 = _run_mlp_gpu_only(obs_actions, q_layers_by_name["qf1"])
            next_action = _run_mlp_gpu_only(batch_next_obs, policy_layers)
            target_in = torch.cat([batch_next_obs, next_action], dim=1)
            tq0 = _run_mlp_gpu_only(target_in, q_layers_by_name["qf0"])
            tq1 = _run_mlp_gpu_only(target_in, q_layers_by_name["qf1"])
            last_q_signal = q0.mean() + q1.mean() + torch.minimum(tq0, tq1).mean()
            gpu_end.record()
            torch.cuda.synchronize(device)
            gpu_phase_ms += float(gpu_start.elapsed_time(gpu_end))

        if done:
            episode_returns.append(episode_return)
            obs_np, _ = env.reset()
            episode_return = 0.0
        else:
            obs_np = next_obs_np

    torch.cuda.synchronize(device)
    elapsed_wall_ms = (time.perf_counter() - started) * 1000.0
    env.close()
    report = {
        "format": "walker_mujoco_gpu_io_benchmark_v1",
        "claim_boundary": (
            "Runs real MuJoCo Walker2d observations/actions with accepted Walker policy/G/transition "
            "weights and device-owned replay tensors. The CPU hosts the MuJoCo environment boundary; "
            "GPU computes policy action and replay transition/G/target-G phases. This is not exact "
            "learning, not gradient/Adam/entropy update parity, and not no-CPU environment execution."
        ),
        "source_prefix": str(prefix),
        "env_id": args.env_id,
        "gpu": _gpu_properties(),
        "config": {
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "replay_capacity": int(args.replay_capacity),
            "seed": int(args.seed),
            "observation_dim": obs_dim,
            "action_dim": action_dim,
        },
        "measured": {
            "elapsed_wall_ms": elapsed_wall_ms,
            "ms_per_env_step_wall": elapsed_wall_ms / args.steps,
            "gpu_phase_ms_total": gpu_phase_ms,
            "gpu_phase_ms_per_step": gpu_phase_ms / args.steps,
            "env_step_ms_total": env_step_ms,
            "env_step_ms_per_step": env_step_ms / args.steps,
            "steps_per_second_wall": args.steps / (elapsed_wall_ms / 1000.0),
        },
        "rollout": {
            "total_return": total_return,
            "completed_episodes": len(episode_returns),
            "episode_returns": episode_returns,
            "partial_episode_return": episode_return,
            "replay_filled": filled,
        },
        "checksums": {
            "last_transition_loss": float(last_transition_loss.detach().cpu()),
            "last_q_signal": float(last_q_signal.detach().cpu()),
            "replay_obs_sum": float(replay_obs.sum().detach().cpu()),
            "replay_actions_sum": float(replay_actions.sum().detach().cpu()),
        },
        "next_bridge": (
            "Add exact update kernels on this same MuJoCo I/O loop."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_mujoco_io": str(output),
        "steps": int(args.steps),
        "ms_per_env_step_wall": report["measured"]["ms_per_env_step_wall"],
        "gpu_phase_ms_per_step": report["measured"]["gpu_phase_ms_per_step"],
        "env_step_ms_per_step": report["measured"]["env_step_ms_per_step"],
        "total_return": total_return,
        "completed_episodes": len(episode_returns),
    }), flush=True)
    return 0



def command_walker_explicit_slowcopy(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    if not model_zip.exists():
        raise SystemExit(f"missing Walker anchor model: {model_zip}")

    device = torch.device("cuda")
    model = SAC.load(model_zip, device=device)
    live_parts = [param.detach().flatten() for param in model.critic.parameters()]
    target_parts = [param.detach().flatten() for param in model.critic_target.parameters()]
    live = torch.cat(live_parts).contiguous()
    target_initial = torch.cat(target_parts).contiguous()
    target_kernel = target_initial.clone()
    target_ref = target_initial.clone()

    # Warm compile/run outside the measured loop.
    _triton_slowcopy(live, target_kernel, args.target_rate, block=args.block)
    torch.cuda.synchronize(device)
    target_kernel.copy_(target_initial)
    target_ref.copy_(target_initial)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.repeats):
        _triton_slowcopy(live, target_kernel, args.target_rate, block=args.block)
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    ref_start = torch.cuda.Event(enable_timing=True)
    ref_end = torch.cuda.Event(enable_timing=True)
    ref_start.record()
    for _ in range(args.repeats):
        target_ref.mul_(1.0 - args.target_rate).add_(live, alpha=args.target_rate)
    ref_end.record()
    torch.cuda.synchronize(device)
    torch_ms = float(ref_start.elapsed_time(ref_end))

    delta = (target_ref - target_kernel).abs()
    max_delta = float(delta.max().detach().cpu()) if delta.numel() else 0.0
    mean_delta = float(delta.mean().detach().cpu()) if delta.numel() else 0.0
    params = int(live.numel())
    report = {
        "format": "walker_explicit_slowcopy_kernel_v1",
        "claim_boundary": (
            "Explicit Triton per-parameter target slow-copy update over the accepted Walker critic/target "
            "weights: target=(1-tau)*target+tau*live. This replaces this one update equation with a "
            "device kernel and compares against PyTorch tensor math. It does not replace gradients, Adam, "
            "entropy, actor/critic losses, or the full learning loop yet."
        ),
        "source_prefix": str(prefix),
        "gpu": _gpu_properties(),
        "config": {
            "target_rate": float(args.target_rate),
            "repeats": int(args.repeats),
            "block": int(args.block),
        },
        "walker_critic_target_parameter_elements": params,
        "measured": {
            "kernel_ms_total": kernel_ms,
            "kernel_us_per_slowcopy": 1000.0 * kernel_ms / args.repeats,
            "kernel_parameter_updates_per_second": (params * args.repeats) / (kernel_ms / 1000.0),
            "torch_ms_total": torch_ms,
            "torch_us_per_slowcopy": 1000.0 * torch_ms / args.repeats,
            "torch_parameter_updates_per_second": (params * args.repeats) / (torch_ms / 1000.0),
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance),
            "tolerance": float(args.tolerance),
        },
        "checksums": {
            "live_sum": float(live.sum().detach().cpu()),
            "target_initial_sum": float(target_initial.sum().detach().cpu()),
            "target_kernel_sum": float(target_kernel.sum().detach().cpu()),
            "target_ref_sum": float(target_ref.sum().detach().cpu()),
        },
        "next_bridge": "Add explicit Adam/gradient-accumulator kernels for one layer, then actor/critic/transition role updates.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_slowcopy": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_per_slowcopy": report["measured"]["kernel_us_per_slowcopy"],
        "params": params,
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1




def command_walker_explicit_linear_grad(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")
    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        observations = _packet_tensor(packet, "replay_batch__observations", device)
        actions = _packet_tensor(packet, "replay_batch__actions", device)
        next_observations = _packet_tensor(packet, "replay_batch__next_observations", device)
        obs_actions = torch.cat([observations, actions], dim=1)
        w0 = _packet_tensor(packet, "before__transition__net__0__weight", device)
        b0 = _packet_tensor(packet, "before__transition__net__0__bias", device)
        w2 = _packet_tensor(packet, "before__transition__net__2__weight", device)
        b2 = _packet_tensor(packet, "before__transition__net__2__bias", device)
        w4 = _packet_tensor(packet, "before__transition__net__4__weight", device)
        b4 = _packet_tensor(packet, "before__transition__net__4__bias", device)

    z0 = _torch_linear(obs_actions, w0, b0, activation="linear")
    hidden0 = torch.relu(z0)
    z2 = _torch_linear(hidden0, w2, b2, activation="linear")
    hidden = torch.relu(z2)
    pred = _torch_linear(hidden, w4, b4, activation="linear")
    # MSE mean gradient wrt final-layer output.
    dy4 = 2.0 * (pred - next_observations) / float(pred.numel())
    if args.layer == "net4":
        layer_name = "transition.net.4"
        presynaptic = hidden
        dy = dy4
        next_bridge = "Add ReLU hidden-layer error transport and gradient accumulation for transition.net.2, then one full transition update."
    elif args.layer == "net2":
        layer_name = "transition.net.2"
        presynaptic = hidden0
        dy = dy4.matmul(w4) * (z2 > 0).to(torch.float32)
        next_bridge = "Add first hidden-layer error transport and gradient accumulation for transition.net.0, then one full transition update."
    elif args.layer == "net0":
        layer_name = "transition.net.0"
        presynaptic = obs_actions
        dy2 = dy4.matmul(w4) * (z2 > 0).to(torch.float32)
        dy = dy2.matmul(w2) * (z0 > 0).to(torch.float32)
        next_bridge = "Combine explicit transition gradients with explicit Adam for one full transition-model update."
    else:
        raise SystemExit(f"unknown --layer {args.layer}")

    # Warm compile/run.
    grad_w_kernel, grad_b_kernel = _triton_linear_grad(presynaptic, dy, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.repeats):
        grad_w_kernel, grad_b_kernel = _triton_linear_grad(presynaptic, dy, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b)
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    ref_start = torch.cuda.Event(enable_timing=True)
    ref_end = torch.cuda.Event(enable_timing=True)
    ref_start.record()
    for _ in range(args.repeats):
        grad_w_ref = dy.t().matmul(presynaptic)
        grad_b_ref = dy.sum(dim=0)
    ref_end.record()
    torch.cuda.synchronize(device)
    torch_ms = float(ref_start.elapsed_time(ref_end))

    delta_w = (grad_w_ref - grad_w_kernel).abs()
    delta_b = (grad_b_ref - grad_b_kernel).abs()
    max_delta = max(float(delta_w.max().detach().cpu()), float(delta_b.max().detach().cpu()))
    mean_delta = (float(delta_w.mean().detach().cpu()) + float(delta_b.mean().detach().cpu())) / 2.0
    grad_elements = int(grad_w_kernel.numel() + grad_b_kernel.numel())
    report = {
        "format": "walker_explicit_linear_grad_kernel_v1",
        "claim_boundary": (
            "Explicit Triton batch64 gradient accumulation for one real Walker transition linear layer. "
            "Uses presynaptic activity and the layer-local error from an exported Walker packet to compute "
            "grad_w=sum_b error_b*pre_b and grad_b=sum_b error_b. For hidden layers, the upstream error "
            "is transported through the downstream weight matrix and ReLU derivative before accumulation. "
            "This replaces autograd gradient transport for this transition layer only; it does not replace "
            "Adam, entropy, actor/critic losses, or the full learning loop."
        ),
        "packet": str(packet_path),
        "layer": layer_name,
        "batch_size": int(presynaptic.shape[0]),
        "input_dim": int(presynaptic.shape[1]),
        "output_dim": int(dy.shape[1]),
        "gradient_elements": grad_elements,
        "gpu": _gpu_properties(),
        "config": {
            "repeats": int(args.repeats),
            "block_o": int(args.block_o),
            "block_i": int(args.block_i),
            "block_b": int(args.block_b),
        },
        "measured": {
            "kernel_ms_total": kernel_ms,
            "kernel_us_per_grad": 1000.0 * kernel_ms / args.repeats,
            "kernel_gradient_elements_per_second": (grad_elements * args.repeats) / (kernel_ms / 1000.0),
            "torch_ms_total": torch_ms,
            "torch_us_per_grad": 1000.0 * torch_ms / args.repeats,
            "torch_gradient_elements_per_second": (grad_elements * args.repeats) / (torch_ms / 1000.0),
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance),
            "tolerance": float(args.tolerance),
        },
        "checksums": {
            "presynaptic_sum": float(presynaptic.sum().detach().cpu()),
            "dy_sum": float(dy.sum().detach().cpu()),
            "grad_w_kernel_sum": float(grad_w_kernel.sum().detach().cpu()),
            "grad_w_ref_sum": float(grad_w_ref.sum().detach().cpu()),
            "grad_b_kernel_sum": float(grad_b_kernel.sum().detach().cpu()),
            "grad_b_ref_sum": float(grad_b_ref.sum().detach().cpu()),
        },
        "next_bridge": next_bridge
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_linear_grad": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_per_grad": report["measured"]["kernel_us_per_grad"],
        "gradient_elements": grad_elements,
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1



def _flatten_transition_params(parts: list[torch.Tensor]) -> tuple[torch.Tensor, list[tuple[int, ...]], list[int]]:
    shapes = [tuple(part.shape) for part in parts]
    sizes = [part.numel() for part in parts]
    flat = torch.cat([part.reshape(-1) for part in parts]).contiguous()
    return flat, shapes, sizes


def _split_flat(flat: torch.Tensor, shapes: list[tuple[int, ...]], sizes: list[int]) -> list[torch.Tensor]:
    chunks = torch.split(flat, sizes)
    return [chunk.reshape(shape) for chunk, shape in zip(chunks, shapes)]



def _mlp3_forward_from_parts(x: torch.Tensor, parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w0, b0, w2, b2, w4, b4 = parts
    z0 = _torch_linear(x, w0, b0, activation="linear")
    h0 = torch.relu(z0)
    z2 = _torch_linear(h0, w2, b2, activation="linear")
    h2 = torch.relu(z2)
    out = _torch_linear(h2, w4, b4, activation="linear")
    return z0, h0, z2, h2, out


def _explicit_mlp3_mse_grads(
    x: torch.Tensor,
    target: torch.Tensor,
    parts: list[torch.Tensor],
    *,
    block_o: int,
    block_i: int,
    block_b: int,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    w0, _b0, w2, _b2, w4, _b4 = parts
    z0, h0, z2, h2, out = _mlp3_forward_from_parts(x, parts)
    dy4 = 2.0 * (out - target) / float(out.numel())
    dy2 = dy4.matmul(w4) * (z2 > 0).to(torch.float32)
    dy0 = dy2.matmul(w2) * (z0 > 0).to(torch.float32)
    gw4, gb4 = _triton_linear_grad(h2, dy4, block_o=block_o, block_i=block_i, block_b=block_b)
    gw2, gb2 = _triton_linear_grad(h0, dy2, block_o=block_o, block_i=block_i, block_b=block_b)
    gw0, gb0 = _triton_linear_grad(x, dy0, block_o=block_o, block_i=block_i, block_b=block_b)
    return [gw0, gb0, gw2, gb2, gw4, gb4], out, torch.nn.functional.mse_loss(out, target)



def _actor_forward_from_parts(x: torch.Tensor, parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w0, b0, w2, b2, w_mu, b_mu, w_logstd, b_logstd = parts
    z0 = _torch_linear(x, w0, b0, activation="linear")
    h0 = torch.relu(z0)
    z2 = _torch_linear(h0, w2, b2, activation="linear")
    h2 = torch.relu(z2)
    mean = _torch_linear(h2, w_mu, b_mu, activation="linear")
    raw_log_std = _torch_linear(h2, w_logstd, b_logstd, activation="linear")
    log_std = torch.clamp(raw_log_std, -20.0, 2.0)
    return z0, h0, z2, h2, mean, raw_log_std, log_std


def _tanh_gaussian_log_prob_from_parts(raw_action: torch.Tensor, action: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    std = torch.exp(log_std)
    gaussian = -0.5 * (((raw_action - mean) / std) ** 2 + 2.0 * log_std + float(np.log(2.0 * np.pi)))
    squash = torch.log(1.0 - action.pow(2) + 1.0e-6)
    return (gaussian - squash).sum(dim=1, keepdim=True)


def _explicit_actor_variational_grads(
    observations: torch.Tensor,
    raw_actions: torch.Tensor,
    actor_parts: list[torch.Tensor],
    critic_qf0_parts: list[torch.Tensor],
    critic_qf1_parts: list[torch.Tensor],
    *,
    ent_coef: float,
    policy_samples: int,
    block_o: int,
    block_i: int,
    block_b: int,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    w0, _b0, w2, _b2, w_mu, _b_mu, w_logstd, _b_logstd = actor_parts
    repeated_observations = observations.repeat_interleave(policy_samples, dim=0)
    action = torch.tanh(raw_actions)
    z0, h0, z2, h2, mean, raw_log_std, log_std = _actor_forward_from_parts(repeated_observations, actor_parts)
    log_prob = _tanh_gaussian_log_prob_from_parts(raw_actions, action, mean, log_std)
    with torch.no_grad():
        critic_input = torch.cat([repeated_observations, action], dim=1)
        _z0q0, _h0q0, _z2q0, _h2q0, q0 = _mlp3_forward_from_parts(critic_input, critic_qf0_parts)
        _z0q1, _h0q1, _z2q1, _h2q1, q1 = _mlp3_forward_from_parts(critic_input, critic_qf1_parts)
        min_q = torch.minimum(q0, q1)
        energy = log_prob.detach() - min_q / float(ent_coef)
        energy = energy.reshape(observations.shape[0], policy_samples)
        energy = energy - energy.mean(dim=1, keepdim=True)
        energy = energy.reshape(-1, 1)
    loss = (energy * log_prob).mean() * float(ent_coef)

    scale = float(ent_coef) * energy / float(log_prob.numel())
    inv_var = torch.exp(-2.0 * log_std)
    diff = raw_actions - mean
    d_mean = scale * diff * inv_var
    d_log_std = scale * (diff.square() * inv_var - 1.0)
    d_raw_log_std = d_log_std * ((raw_log_std >= -20.0) & (raw_log_std <= 2.0)).to(torch.float32)

    grad_mu_w, grad_mu_b = _triton_linear_grad(h2, d_mean, block_o=block_o, block_i=block_i, block_b=block_b)
    grad_logstd_w, grad_logstd_b = _triton_linear_grad(h2, d_raw_log_std, block_o=block_o, block_i=block_i, block_b=block_b)
    dh2 = d_mean.matmul(w_mu) + d_raw_log_std.matmul(w_logstd)
    dz2 = dh2 * (z2 > 0).to(torch.float32)
    grad_w2, grad_b2 = _triton_linear_grad(h0, dz2, block_o=block_o, block_i=block_i, block_b=block_b)
    dz0 = dz2.matmul(w2) * (z0 > 0).to(torch.float32)
    grad_w0, grad_b0 = _triton_linear_grad(repeated_observations, dz0, block_o=block_o, block_i=block_i, block_b=block_b)
    return [grad_w0, grad_b0, grad_w2, grad_b2, grad_mu_w, grad_mu_b, grad_logstd_w, grad_logstd_b], loss, log_prob


def command_walker_explicit_actor_update(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")

    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        observations = _packet_tensor(packet, "replay_batch__observations", device)
        raw_actions = _packet_tensor(packet, "cached__variational_policy_raw_actions", device)
        cached_loss = _packet_tensor(packet, "cached__variational_policy_loss", device).reshape(1)
        actor_parts = [
            _packet_tensor(packet, "before__actor__latent_pi__0__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__0__bias", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__bias", device),
            _packet_tensor(packet, "before__actor__mu__weight", device),
            _packet_tensor(packet, "before__actor__mu__bias", device),
            _packet_tensor(packet, "before__actor__log_std__weight", device),
            _packet_tensor(packet, "before__actor__log_std__bias", device),
        ]
        after_parts = [
            _packet_tensor(packet, "after__actor__latent_pi__0__weight", device),
            _packet_tensor(packet, "after__actor__latent_pi__0__bias", device),
            _packet_tensor(packet, "after__actor__latent_pi__2__weight", device),
            _packet_tensor(packet, "after__actor__latent_pi__2__bias", device),
            _packet_tensor(packet, "after__actor__mu__weight", device),
            _packet_tensor(packet, "after__actor__mu__bias", device),
            _packet_tensor(packet, "after__actor__log_std__weight", device),
            _packet_tensor(packet, "after__actor__log_std__bias", device),
        ]
        critic_qf0_parts = [
            _packet_tensor(packet, "after__critic__qf0__0__weight", device),
            _packet_tensor(packet, "after__critic__qf0__0__bias", device),
            _packet_tensor(packet, "after__critic__qf0__2__weight", device),
            _packet_tensor(packet, "after__critic__qf0__2__bias", device),
            _packet_tensor(packet, "after__critic__qf0__4__weight", device),
            _packet_tensor(packet, "after__critic__qf0__4__bias", device),
        ]
        critic_qf1_parts = [
            _packet_tensor(packet, "after__critic__qf1__0__weight", device),
            _packet_tensor(packet, "after__critic__qf1__0__bias", device),
            _packet_tensor(packet, "after__critic__qf1__2__weight", device),
            _packet_tensor(packet, "after__critic__qf1__2__bias", device),
            _packet_tensor(packet, "after__critic__qf1__4__weight", device),
            _packet_tensor(packet, "after__critic__qf1__4__bias", device),
        ]
        if "before__actor_optimizer__state_0__exp_avg" in packet.files:
            before_m_parts = [
                _packet_tensor(packet, f"before__actor_optimizer__state_{idx}__exp_avg", device).flatten()
                for idx in range(8)
            ]
            before_v_parts = [
                _packet_tensor(packet, f"before__actor_optimizer__state_{idx}__exp_avg_sq", device).flatten()
                for idx in range(8)
            ]
            step_before = int(np.asarray(packet["before__actor_optimizer__state_0__step"]).reshape(-1)[0])
        else:
            before_m_parts = [torch.zeros_like(part).flatten() for part in actor_parts]
            before_v_parts = [torch.zeros_like(part).flatten() for part in actor_parts]
            step_before = 0
        after_m_parts = [
            _packet_tensor(packet, f"after__actor_optimizer__state_{idx}__exp_avg", device).flatten()
            for idx in range(8)
        ]
        after_v_parts = [
            _packet_tensor(packet, f"after__actor_optimizer__state_{idx}__exp_avg_sq", device).flatten()
            for idx in range(8)
        ]
        step_after_packet = int(np.asarray(packet["after__actor_optimizer__state_0__step"]).reshape(-1)[0])
        meta = json.loads(str(packet["meta_json"]))

    policy_samples = int(meta.get("policy_samples", args.policy_samples))
    ent_coef = float(meta.get("ent_coef_before", 1.0))
    expected_raw_rows = int(observations.shape[0]) * policy_samples
    if raw_actions.shape[0] != expected_raw_rows:
        raise SystemExit(f"cached raw action rows {raw_actions.shape[0]} do not match batch*policy_samples {expected_raw_rows}")

    flat_initial, shapes, sizes = _flatten_transition_params(actor_parts)
    flat_after_packet, _after_shapes, _after_sizes = _flatten_transition_params(after_parts)
    flat_m_before = torch.cat(before_m_parts).contiguous()
    flat_v_before = torch.cat(before_v_parts).contiguous()
    flat_m_after_packet = torch.cat(after_m_parts).contiguous()
    flat_v_after_packet = torch.cat(after_v_parts).contiguous()

    warm_grads, _warm_loss, _warm_log_prob = _explicit_actor_variational_grads(
        observations,
        raw_actions,
        actor_parts,
        critic_qf0_parts,
        critic_qf1_parts,
        ent_coef=ent_coef,
        policy_samples=policy_samples,
        block_o=args.block_o,
        block_i=args.block_i,
        block_b=args.block_b,
    )
    warm_flat_grad, _warm_shapes, _warm_sizes = _flatten_transition_params(warm_grads)
    warm_weight = flat_initial.clone()
    warm_m = flat_m_before.clone()
    warm_v = flat_v_before.clone()
    _triton_adam_update(warm_weight, warm_flat_grad, warm_m, warm_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=step_before + 1, block=args.block)
    torch.cuda.synchronize(device)

    weight_kernel = flat_initial.clone()
    m_kernel = flat_m_before.clone()
    v_kernel = flat_v_before.clone()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    grads, loss_kernel, log_prob_kernel = _explicit_actor_variational_grads(
        observations,
        raw_actions,
        actor_parts,
        critic_qf0_parts,
        critic_qf1_parts,
        ent_coef=ent_coef,
        policy_samples=policy_samples,
        block_o=args.block_o,
        block_i=args.block_i,
        block_b=args.block_b,
    )
    flat_grad_kernel, _grad_shapes, _grad_sizes = _flatten_transition_params(grads)
    _triton_adam_update(weight_kernel, flat_grad_kernel, m_kernel, v_kernel, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=step_before + 1, block=args.block)
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    # Tensor reference uses the same explicit local-gradient equations, with no autograd.
    ref_grads, loss_ref, log_prob_ref = _explicit_actor_variational_grads(
        observations,
        raw_actions,
        actor_parts,
        critic_qf0_parts,
        critic_qf1_parts,
        ent_coef=ent_coef,
        policy_samples=policy_samples,
        block_o=args.block_o,
        block_i=args.block_i,
        block_b=args.block_b,
    )
    flat_grad_ref, _ref_shapes, _ref_sizes = _flatten_transition_params(ref_grads)
    weight_ref = flat_initial.clone()
    m_ref = flat_m_before.clone()
    v_ref = flat_v_before.clone()
    m_ref.mul_(args.beta1).add_(flat_grad_ref, alpha=1.0 - args.beta1)
    v_ref.mul_(args.beta2).addcmul_(flat_grad_ref, flat_grad_ref, value=1.0 - args.beta2)
    m_hat = m_ref / (1.0 - args.beta1 ** (step_before + 1))
    v_hat = v_ref / (1.0 - args.beta2 ** (step_before + 1))
    weight_ref.addcdiv_(m_hat, v_hat.sqrt().add(args.eps), value=-args.learning_rate)

    deltas = {
        "grad": (flat_grad_ref - flat_grad_kernel).abs(),
        "weight": (weight_ref - weight_kernel).abs(),
        "m": (m_ref - m_kernel).abs(),
        "v": (v_ref - v_kernel).abs(),
        "loss_vs_cached": (loss_kernel.reshape(1) - cached_loss).abs(),
        "weight_vs_packet_after": (flat_after_packet - weight_kernel).abs(),
        "m_vs_packet_after": (flat_m_after_packet - m_kernel).abs(),
        "v_vs_packet_after": (flat_v_after_packet - v_kernel).abs(),
    }
    max_delta = max(float(delta.max().detach().cpu()) for delta in deltas.values())
    mean_delta = sum(float(delta.mean().detach().cpu()) for delta in deltas.values()) / len(deltas)
    report = {
        "format": "walker_explicit_actor_variational_update_v1",
        "claim_boundary": (
            "One explicit variational policy/actor update on a real Walker packet. "
            "The command consumes cached variational raw action samples from the packet, computes the "
            "detached energy term with the packet's after-critic state, transports local log-probability "
            "gradients through the actor MLP, and applies explicit Adam. This replaces the actor backward/optimizer "
            "step for one packet only; it is not the full learner loop."
        ),
        "packet": str(packet_path),
        "batch_size": int(observations.shape[0]),
        "policy_samples": policy_samples,
        "actor_parameter_elements": int(flat_initial.numel()),
        "gpu": _gpu_properties(),
        "config": {
            "learning_rate": float(args.learning_rate),
            "beta1": float(args.beta1),
            "beta2": float(args.beta2),
            "eps": float(args.eps),
            "ent_coef_before": ent_coef,
            "step_before": step_before,
            "step_after": step_before + 1,
            "step_after_packet": step_after_packet,
            "block": int(args.block),
            "block_o": int(args.block_o),
            "block_i": int(args.block_i),
            "block_b": int(args.block_b),
        },
        "measured": {
            "kernel_ms_one_actor_update": kernel_ms,
            "kernel_us_one_actor_update": 1000.0 * kernel_ms,
        },
        "losses": {
            "kernel": float(loss_kernel.detach().cpu()),
            "ref": float(loss_ref.detach().cpu()),
            "cached_packet": float(cached_loss.detach().cpu()[0]),
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance and step_after_packet == step_before + 1),
            "tolerance": float(args.tolerance),
        },
        "checksums": {
            "log_prob_kernel_sum": float(log_prob_kernel.sum().detach().cpu()),
            "log_prob_ref_sum": float(log_prob_ref.sum().detach().cpu()),
            "flat_grad_kernel_sum": float(flat_grad_kernel.sum().detach().cpu()),
            "flat_grad_ref_sum": float(flat_grad_ref.sum().detach().cpu()),
            "weight_kernel_sum": float(weight_kernel.sum().detach().cpu()),
            "weight_ref_sum": float(weight_ref.sum().detach().cpu()),
            "weight_packet_after_sum": float(flat_after_packet.sum().detach().cpu()),
            "m_packet_after_sum": float(flat_m_after_packet.sum().detach().cpu()),
            "v_packet_after_sum": float(flat_v_after_packet.sum().detach().cpu()),
        },
        "next_bridge": "Compose transition + critic + actor + entropy + target updates in the frozen packet order and check after-state hashes."
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_actor_update": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_one_actor_update": report["measured"]["kernel_us_one_actor_update"],
        "loss_kernel": report["losses"]["kernel"],
        "loss_cached_packet": report["losses"]["cached_packet"],
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1


def command_walker_explicit_critic_update(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")
    if args.head not in ("qf0", "qf1"):
        raise SystemExit("--head must be qf0 or qf1")
    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        observations = _packet_tensor(packet, "replay_batch__observations", device)
        actions = _packet_tensor(packet, "replay_batch__actions", device)
        rewards = _packet_tensor(packet, "replay_batch__rewards", device)
        next_observations = _packet_tensor(packet, "replay_batch__next_observations", device)
        dones = _packet_tensor(packet, "replay_batch__dones", device)
        obs_actions = torch.cat([observations, actions], dim=1)
        parts = [
            _packet_tensor(packet, f"before__critic__{args.head}__0__weight", device),
            _packet_tensor(packet, f"before__critic__{args.head}__0__bias", device),
            _packet_tensor(packet, f"before__critic__{args.head}__2__weight", device),
            _packet_tensor(packet, f"before__critic__{args.head}__2__bias", device),
            _packet_tensor(packet, f"before__critic__{args.head}__4__weight", device),
            _packet_tensor(packet, f"before__critic__{args.head}__4__bias", device),
        ]
        target_parts = [
            _packet_tensor(packet, f"before__critic_target__{args.head}__0__weight", device),
            _packet_tensor(packet, f"before__critic_target__{args.head}__0__bias", device),
            _packet_tensor(packet, f"before__critic_target__{args.head}__2__weight", device),
            _packet_tensor(packet, f"before__critic_target__{args.head}__2__bias", device),
            _packet_tensor(packet, f"before__critic_target__{args.head}__4__weight", device),
            _packet_tensor(packet, f"before__critic_target__{args.head}__4__bias", device),
        ]
        target_qf0_parts = [
            _packet_tensor(packet, "before__critic_target__qf0__0__weight", device),
            _packet_tensor(packet, "before__critic_target__qf0__0__bias", device),
            _packet_tensor(packet, "before__critic_target__qf0__2__weight", device),
            _packet_tensor(packet, "before__critic_target__qf0__2__bias", device),
            _packet_tensor(packet, "before__critic_target__qf0__4__weight", device),
            _packet_tensor(packet, "before__critic_target__qf0__4__bias", device),
        ]
        target_qf1_parts = [
            _packet_tensor(packet, "before__critic_target__qf1__0__weight", device),
            _packet_tensor(packet, "before__critic_target__qf1__0__bias", device),
            _packet_tensor(packet, "before__critic_target__qf1__2__weight", device),
            _packet_tensor(packet, "before__critic_target__qf1__2__bias", device),
            _packet_tensor(packet, "before__critic_target__qf1__4__weight", device),
            _packet_tensor(packet, "before__critic_target__qf1__4__bias", device),
        ]
        policy_parts = [
            _packet_tensor(packet, "before__actor__latent_pi__0__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__0__bias", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__bias", device),
            _packet_tensor(packet, "before__actor__mu__weight", device),
            _packet_tensor(packet, "before__actor__mu__bias", device),
        ]
        policy_logstd_parts = [
            _packet_tensor(packet, "before__actor__latent_pi__0__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__0__bias", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__bias", device),
            _packet_tensor(packet, "before__actor__log_std__weight", device),
            _packet_tensor(packet, "before__actor__log_std__bias", device),
        ]
        transition_parts = [
            _packet_tensor(packet, "before__transition__net__0__weight", device),
            _packet_tensor(packet, "before__transition__net__0__bias", device),
            _packet_tensor(packet, "before__transition__net__2__weight", device),
            _packet_tensor(packet, "before__transition__net__2__bias", device),
            _packet_tensor(packet, "before__transition__net__4__weight", device),
            _packet_tensor(packet, "before__transition__net__4__bias", device),
        ]
        cached_log_prob = _packet_tensor(packet, "cached__entropy_log_prob", device)
        cached_target_next_actions = _packet_tensor(packet, "cached__target_next_actions", device) if "cached__target_next_actions" in packet.files else None
        cached_target_next_log_prob = _packet_tensor(packet, "cached__target_next_log_prob", device) if "cached__target_next_log_prob" in packet.files else None
        cached_target_q = _packet_tensor(packet, "cached__target_q_real_successor", device) if "cached__target_q_real_successor" in packet.files else None
        after_parts = [
            _packet_tensor(packet, f"after__critic__{args.head}__0__weight", device),
            _packet_tensor(packet, f"after__critic__{args.head}__0__bias", device),
            _packet_tensor(packet, f"after__critic__{args.head}__2__weight", device),
            _packet_tensor(packet, f"after__critic__{args.head}__2__bias", device),
            _packet_tensor(packet, f"after__critic__{args.head}__4__weight", device),
            _packet_tensor(packet, f"after__critic__{args.head}__4__bias", device),
        ]
        state_offset = 0 if args.head == "qf0" else 6
        if f"before__critic_optimizer__state_{state_offset}__exp_avg" in packet.files:
            before_m_parts = [
                _packet_tensor(packet, f"before__critic_optimizer__state_{state_offset + idx}__exp_avg", device).flatten()
                for idx in range(6)
            ]
            before_v_parts = [
                _packet_tensor(packet, f"before__critic_optimizer__state_{state_offset + idx}__exp_avg_sq", device).flatten()
                for idx in range(6)
            ]
            step_before = int(np.asarray(packet[f"before__critic_optimizer__state_{state_offset}__step"]).reshape(-1)[0])
        else:
            before_m_parts = [torch.zeros_like(part).flatten() for part in parts]
            before_v_parts = [torch.zeros_like(part).flatten() for part in parts]
            step_before = 0
        after_m_parts = [
            _packet_tensor(packet, f"after__critic_optimizer__state_{state_offset + idx}__exp_avg", device).flatten()
            for idx in range(6)
        ]
        after_v_parts = [
            _packet_tensor(packet, f"after__critic_optimizer__state_{state_offset + idx}__exp_avg_sq", device).flatten()
            for idx in range(6)
        ]
        step_after_packet = int(np.asarray(packet[f"after__critic_optimizer__state_{state_offset}__step"]).reshape(-1)[0])
        meta = json.loads(str(packet["meta_json"]))

    with torch.no_grad():
        if args.cached_target_q:
            if cached_target_q is None:
                raise SystemExit("packet is missing cached target Q; regenerate forced packets")
            target_next_q = torch.zeros_like(cached_target_q)
            entropy_term = torch.zeros_like(cached_target_q)
            transition_bonus = torch.zeros_like(cached_target_q)
            q_target = cached_target_q
        else:
            if args.cached_target_actions:
                if cached_target_next_actions is None or cached_target_next_log_prob is None:
                    raise SystemExit("packet is missing cached target actions/log-probs; regenerate forced packets")
                next_action = cached_target_next_actions
            else:
                _z0p, _h0p, _z2p, _h2p, next_action_raw = _mlp3_forward_from_parts(next_observations, policy_parts)
                next_action = torch.tanh(next_action_raw) if args.policy_output_tanh else next_action_raw
            target_input = torch.cat([next_observations, next_action], dim=1)
            if args.twin_min_target:
                _z0t0, _h0t0, _z2t0, _h2t0, target_q0 = _mlp3_forward_from_parts(target_input, target_qf0_parts)
                _z0t1, _h0t1, _z2t1, _h2t1, target_q1 = _mlp3_forward_from_parts(target_input, target_qf1_parts)
                target_next_q = torch.minimum(target_q0, target_q1)
            else:
                _z0t, _h0t, _z2t, _h2t, target_next_q = _mlp3_forward_from_parts(target_input, target_parts)
            entropy_term = torch.zeros_like(target_next_q)
            if args.entropy_target:
                if args.cached_target_actions and cached_target_next_log_prob is not None:
                    next_log_prob_proxy = cached_target_next_log_prob
                elif args.entropy_source == "cached":
                    next_log_prob_proxy = cached_log_prob
                else:
                    _z0ls, _h0ls, _z2ls, _h2ls, next_log_std = _mlp3_forward_from_parts(next_observations, policy_logstd_parts)
                    next_log_std = torch.clamp(next_log_std, -20.0, 2.0)
                    next_log_prob_proxy = -next_log_std.sum(dim=1, keepdim=True)
                ent_coef = float(meta.get("ent_coef_before", 1.0))
                entropy_term = ent_coef * next_log_prob_proxy
                target_next_q = target_next_q - entropy_term
            transition_bonus = torch.zeros_like(target_next_q)
            if args.transition_coupling_target:
                _z0tr, _h0tr, _z2tr, _h2tr, predicted_next = _transition_forward_from_parts(obs_actions, transition_parts)
                per_sample_transition_error = (predicted_next - next_observations).square().mean(dim=1, keepdim=True)
                coupling = float(meta.get("transition_coupling_before", args.transition_coupling))
                if coupling == 0.0 and args.transition_coupling > 0.0:
                    coupling = float(args.transition_coupling)
                transition_bonus = coupling * per_sample_transition_error
            q_target = rewards + transition_bonus + (1.0 - dones) * args.discount * target_next_q

    flat_initial, shapes, sizes = _flatten_transition_params(parts)
    flat_after_packet, _after_shapes, _after_sizes = _flatten_transition_params(after_parts)
    flat_m_before = torch.cat(before_m_parts).contiguous()
    flat_v_before = torch.cat(before_v_parts).contiguous()
    flat_m_after_packet = torch.cat(after_m_parts).contiguous()
    flat_v_after_packet = torch.cat(after_v_parts).contiguous()

    warm_grads, _warm_out, _warm_loss = _explicit_mlp3_mse_grads(
        obs_actions,
        q_target,
        parts,
        block_o=args.block_o,
        block_i=args.block_i,
        block_b=args.block_b,
    )
    warm_flat_grad, _warm_shapes, _warm_sizes = _flatten_transition_params(warm_grads)
    warm_flat_grad = warm_flat_grad * float(args.loss_scale)
    warm_weight = flat_initial.clone()
    warm_m = flat_m_before.clone()
    warm_v = flat_v_before.clone()
    _triton_adam_update(warm_weight, warm_flat_grad, warm_m, warm_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=step_before + 1, block=args.block)
    torch.cuda.synchronize(device)

    weight_kernel = flat_initial.clone()
    m_kernel = flat_m_before.clone()
    v_kernel = flat_v_before.clone()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    grads, q_before_kernel, loss_before_kernel = _explicit_mlp3_mse_grads(
        obs_actions,
        q_target,
        parts,
        block_o=args.block_o,
        block_i=args.block_i,
        block_b=args.block_b,
    )
    flat_grad_kernel, _grad_shapes, _grad_sizes = _flatten_transition_params(grads)
    flat_grad_kernel = flat_grad_kernel * float(args.loss_scale)
    _triton_adam_update(weight_kernel, flat_grad_kernel, m_kernel, v_kernel, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=step_before + 1, block=args.block)
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    z0_ref, h0_ref, z2_ref, h2_ref, q_before_ref = _mlp3_forward_from_parts(obs_actions, parts)
    dy4_ref = 2.0 * (q_before_ref - q_target) / float(q_before_ref.numel())
    dy2_ref = dy4_ref.matmul(parts[4]) * (z2_ref > 0).to(torch.float32)
    dy0_ref = dy2_ref.matmul(parts[2]) * (z0_ref > 0).to(torch.float32)
    ref_grads = [
        dy0_ref.t().matmul(obs_actions),
        dy0_ref.sum(dim=0),
        dy2_ref.t().matmul(h0_ref),
        dy2_ref.sum(dim=0),
        dy4_ref.t().matmul(h2_ref),
        dy4_ref.sum(dim=0),
    ]
    flat_grad_ref, _ref_shapes, _ref_sizes = _flatten_transition_params(ref_grads)
    flat_grad_ref = flat_grad_ref * float(args.loss_scale)
    weight_ref = flat_initial.clone()
    m_ref = flat_m_before.clone()
    v_ref = flat_v_before.clone()
    m_ref.mul_(args.beta1).add_(flat_grad_ref, alpha=1.0 - args.beta1)
    v_ref.mul_(args.beta2).addcmul_(flat_grad_ref, flat_grad_ref, value=1.0 - args.beta2)
    m_hat = m_ref / (1.0 - args.beta1 ** (step_before + 1))
    v_hat = v_ref / (1.0 - args.beta2 ** (step_before + 1))
    weight_ref.addcdiv_(m_hat, v_hat.sqrt().add(args.eps), value=-args.learning_rate)

    updated_parts_kernel = _split_flat(weight_kernel, shapes, sizes)
    updated_parts_ref = _split_flat(weight_ref, shapes, sizes)
    _z0k, _h0k, _z2k, _h2k, q_kernel_after = _mlp3_forward_from_parts(obs_actions, updated_parts_kernel)
    _z0r, _h0r, _z2r, _h2r, q_ref_after = _mlp3_forward_from_parts(obs_actions, updated_parts_ref)
    loss_before = torch.nn.functional.mse_loss(q_before_ref, q_target)
    loss_kernel_after = torch.nn.functional.mse_loss(q_kernel_after, q_target)
    loss_ref_after = torch.nn.functional.mse_loss(q_ref_after, q_target)

    deltas = {
        "grad": (flat_grad_ref - flat_grad_kernel).abs(),
        "weight": (weight_ref - weight_kernel).abs(),
        "m": (m_ref - m_kernel).abs(),
        "v": (v_ref - v_kernel).abs(),
        "q_before": (q_before_ref - q_before_kernel).abs(),
        "q_after": (q_ref_after - q_kernel_after).abs(),
        "weight_vs_packet_after": (flat_after_packet - weight_kernel).abs(),
        "m_vs_packet_after": (flat_m_after_packet - m_kernel).abs(),
        "v_vs_packet_after": (flat_v_after_packet - v_kernel).abs(),
    }
    max_delta = max(float(delta.max().detach().cpu()) for delta in deltas.values())
    mean_delta = sum(float(delta.mean().detach().cpu()) for delta in deltas.values()) / len(deltas)
    report = {
        "format": "walker_explicit_critic_head_update_v1",
        "claim_boundary": (
            "One explicit G/critic-head update on a real Walker packet: configurable target-Q construction "
            "with twin-min target heads, entropy-shaped target term, and transition-coupling bonus, followed "
            "by ReLU error transport, batch64 gradient accumulation for one Q MLP, and explicit Adam arithmetic "
            "over that head's parameters. This replaces autograd/optimizer arithmetic for this critic head only. "
            "Stochastic next-action/log-prob replay is still approximate unless exact RNG samples are provided."
        ),
        "packet": str(packet_path),
        "head": args.head,
        "batch_size": int(obs_actions.shape[0]),
        "critic_head_parameter_elements": int(flat_initial.numel()),
        "gpu": _gpu_properties(),
        "config": {
            "learning_rate": float(args.learning_rate),
            "beta1": float(args.beta1),
            "beta2": float(args.beta2),
            "eps": float(args.eps),
            "discount": float(args.discount),
            "loss_scale": float(args.loss_scale),
            "policy_output_tanh": bool(args.policy_output_tanh),
            "cached_target_actions": bool(args.cached_target_actions),
            "cached_target_q": bool(args.cached_target_q),
            "twin_min_target": bool(args.twin_min_target),
            "entropy_target": bool(args.entropy_target),
            "entropy_source": args.entropy_source,
            "transition_coupling_target": bool(args.transition_coupling_target),
            "transition_coupling": float(args.transition_coupling),
            "step_before": step_before,
            "step_after": step_before + 1,
            "step_after_packet": step_after_packet,
            "block": int(args.block),
            "block_o": int(args.block_o),
            "block_i": int(args.block_i),
            "block_b": int(args.block_b),
        },
        "measured": {
            "kernel_ms_one_critic_head_update": kernel_ms,
            "kernel_us_one_critic_head_update": 1000.0 * kernel_ms,
        },
        "losses": {
            "before": float(loss_before.detach().cpu()),
            "kernel_after": float(loss_kernel_after.detach().cpu()),
            "ref_after": float(loss_ref_after.detach().cpu()),
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance and step_after_packet == step_before + 1),
            "tolerance": float(args.tolerance),
        },
        "checksums": {
            "q_target_sum": float(q_target.sum().detach().cpu()),
            "entropy_term_sum": float(entropy_term.sum().detach().cpu()),
            "transition_bonus_sum": float(transition_bonus.sum().detach().cpu()),
            "flat_grad_kernel_sum": float(flat_grad_kernel.sum().detach().cpu()),
            "flat_grad_ref_sum": float(flat_grad_ref.sum().detach().cpu()),
            "weight_kernel_sum": float(weight_kernel.sum().detach().cpu()),
            "weight_ref_sum": float(weight_ref.sum().detach().cpu()),
            "weight_packet_after_sum": float(flat_after_packet.sum().detach().cpu()),
            "m_packet_after_sum": float(flat_m_after_packet.sum().detach().cpu()),
            "v_packet_after_sum": float(flat_v_after_packet.sum().detach().cpu()),
        },
        "next_bridge": "Wire both critic heads together with optimizer state parity, then add actor/policy explicit update parity."
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_critic_update": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_one_critic_head_update": report["measured"]["kernel_us_one_critic_head_update"],
        "loss_before": report["losses"]["before"],
        "loss_kernel_after": report["losses"]["kernel_after"],
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1


def _critic_param_keys(prefix: str) -> list[str]:
    keys = []
    for head in ("qf0", "qf1"):
        for layer in ("0", "2", "4"):
            keys.append(f"{prefix}__{head}__{layer}__weight")
            keys.append(f"{prefix}__{head}__{layer}__bias")
    return keys


def command_walker_explicit_packet_target_update(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")

    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        live_after_parts = [_packet_tensor(packet, key, device).flatten() for key in _critic_param_keys("after__critic")]
        target_before_parts = [_packet_tensor(packet, key, device).flatten() for key in _critic_param_keys("before__critic_target")]
        target_after_parts = [_packet_tensor(packet, key, device).flatten() for key in _critic_param_keys("after__critic_target")]
        live_after = torch.cat(live_after_parts).contiguous()
        target_before = torch.cat(target_before_parts).contiguous()
        target_after_packet = torch.cat(target_after_parts).contiguous()
        meta = json.loads(str(packet["meta_json"]))

    tau = float(meta.get("target_rate", args.target_rate))
    warm_target = target_before.clone()
    _triton_slowcopy(live_after, warm_target, tau, block=args.block)
    torch.cuda.synchronize(device)

    target_kernel = target_before.clone()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _triton_slowcopy(live_after, target_kernel, tau, block=args.block)
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    target_ref = target_before.mul(1.0 - tau).add(live_after, alpha=tau)
    deltas = {
        "target_vs_tensor_ref": (target_ref - target_kernel).abs(),
        "target_vs_packet_after": (target_after_packet - target_kernel).abs(),
    }
    max_delta = max(float(delta.max().detach().cpu()) for delta in deltas.values())
    mean_delta = sum(float(delta.mean().detach().cpu()) for delta in deltas.values()) / len(deltas)
    report = {
        "format": "walker_explicit_packet_target_update_v1",
        "claim_boundary": (
            "One explicit target-network slow-copy update on a real Walker packet. "
            "The kernel updates the packet's before critic-target vector using the packet's after live critic "
            "vector and compares against the packet's recorded after critic-target state. This replaces only "
            "the target slow-copy step; it is not the full learner loop."
        ),
        "packet": str(packet_path),
        "critic_target_parameter_elements": int(target_kernel.numel()),
        "gpu": _gpu_properties(),
        "config": {
            "target_rate": tau,
            "block": int(args.block),
        },
        "measured": {
            "kernel_ms_one_packet_target_update": kernel_ms,
            "kernel_us_one_packet_target_update": 1000.0 * kernel_ms,
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance),
            "tolerance": float(args.tolerance),
        },
        "checksums": {
            "live_after_sum": float(live_after.sum().detach().cpu()),
            "target_before_sum": float(target_before.sum().detach().cpu()),
            "target_kernel_sum": float(target_kernel.sum().detach().cpu()),
            "target_packet_after_sum": float(target_after_packet.sum().detach().cpu()),
        },
        "next_bridge": "Compose transition + critic + entropy + target updates in packet order, then add actor/policy explicit update parity once stochastic samples are exported."
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_packet_target_update": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_one_packet_target_update": report["measured"]["kernel_us_one_packet_target_update"],
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1


def command_walker_explicit_entropy_update(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")

    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        log_prob = _packet_tensor(packet, "cached__entropy_log_prob", device)
        log_ent_coef_before = _packet_tensor(packet, "before__log_ent_coef", device).reshape(1)
        log_ent_coef_after = _packet_tensor(packet, "after__log_ent_coef", device).reshape(1)
        if "before__entropy_optimizer__state_0__exp_avg" in packet.files:
            m_before = _packet_tensor(packet, "before__entropy_optimizer__state_0__exp_avg", device).reshape(1)
            v_before = _packet_tensor(packet, "before__entropy_optimizer__state_0__exp_avg_sq", device).reshape(1)
            step_before = int(np.asarray(packet["before__entropy_optimizer__state_0__step"]).reshape(-1)[0])
        else:
            m_before = torch.zeros_like(log_ent_coef_before)
            v_before = torch.zeros_like(log_ent_coef_before)
            step_before = 0
        m_after_packet = _packet_tensor(packet, "after__entropy_optimizer__state_0__exp_avg", device).reshape(1)
        v_after_packet = _packet_tensor(packet, "after__entropy_optimizer__state_0__exp_avg_sq", device).reshape(1)
        step_after_packet = int(np.asarray(packet["after__entropy_optimizer__state_0__step"]).reshape(-1)[0])
        meta = json.loads(str(packet["meta_json"]))

    target_entropy = float(meta.get("target_entropy", args.target_entropy))
    grad_value = -(log_prob + target_entropy).mean().reshape(1)

    warm_weight = log_ent_coef_before.clone()
    warm_m = m_before.clone()
    warm_v = v_before.clone()
    _triton_adam_update(
        warm_weight,
        grad_value,
        warm_m,
        warm_v,
        lr=args.learning_rate,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        step=step_before + 1,
        block=args.block,
    )
    torch.cuda.synchronize(device)

    weight_kernel = log_ent_coef_before.clone()
    m_kernel = m_before.clone()
    v_kernel = v_before.clone()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _triton_adam_update(
        weight_kernel,
        grad_value,
        m_kernel,
        v_kernel,
        lr=args.learning_rate,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        step=step_before + 1,
        block=args.block,
    )
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    weight_ref = log_ent_coef_before.clone()
    m_ref = m_before.clone()
    v_ref = v_before.clone()
    m_ref.mul_(args.beta1).add_(grad_value, alpha=1.0 - args.beta1)
    v_ref.mul_(args.beta2).addcmul_(grad_value, grad_value, value=1.0 - args.beta2)
    m_hat = m_ref / (1.0 - args.beta1 ** (step_before + 1))
    v_hat = v_ref / (1.0 - args.beta2 ** (step_before + 1))
    weight_ref.addcdiv_(m_hat, v_hat.sqrt().add(args.eps), value=-args.learning_rate)

    deltas = {
        "weight_vs_tensor_ref": (weight_ref - weight_kernel).abs(),
        "m_vs_tensor_ref": (m_ref - m_kernel).abs(),
        "v_vs_tensor_ref": (v_ref - v_kernel).abs(),
        "weight_vs_packet_after": (log_ent_coef_after - weight_kernel).abs(),
        "m_vs_packet_after": (m_after_packet - m_kernel).abs(),
        "v_vs_packet_after": (v_after_packet - v_kernel).abs(),
    }
    max_delta = max(float(delta.max().detach().cpu()) for delta in deltas.values())
    mean_delta = sum(float(delta.mean().detach().cpu()) for delta in deltas.values()) / len(deltas)
    report = {
        "format": "walker_explicit_entropy_update_v1",
        "claim_boundary": (
            "One explicit automatic entropy/temperature update on a real Walker packet. "
            "The scalar precision-temperature state, Adam moments, and Adam arithmetic are "
            "owned explicitly here instead of hidden inside a PyTorch optimizer. This replaces "
            "only the entropy optimizer step; it is not the full learner loop."
        ),
        "packet": str(packet_path),
        "batch_size": int(log_prob.shape[0]),
        "gpu": _gpu_properties(),
        "config": {
            "learning_rate": float(args.learning_rate),
            "beta1": float(args.beta1),
            "beta2": float(args.beta2),
            "eps": float(args.eps),
            "target_entropy": target_entropy,
            "step_before": step_before,
            "step_after": step_before + 1,
            "block": int(args.block),
        },
        "measured": {
            "kernel_ms_one_entropy_update": kernel_ms,
            "kernel_us_one_entropy_update": 1000.0 * kernel_ms,
        },
        "values": {
            "entropy_gradient": float(grad_value.detach().cpu()[0]),
            "log_ent_coef_before": float(log_ent_coef_before.detach().cpu()[0]),
            "log_ent_coef_kernel_after": float(weight_kernel.detach().cpu()[0]),
            "log_ent_coef_ref_after": float(weight_ref.detach().cpu()[0]),
            "log_ent_coef_packet_after": float(log_ent_coef_after.detach().cpu()[0]),
            "m_kernel_after": float(m_kernel.detach().cpu()[0]),
            "m_packet_after": float(m_after_packet.detach().cpu()[0]),
            "v_kernel_after": float(v_kernel.detach().cpu()[0]),
            "v_packet_after": float(v_after_packet.detach().cpu()[0]),
            "step_packet_after": step_after_packet,
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance and step_after_packet == step_before + 1),
            "tolerance": float(args.tolerance),
        },
        "next_bridge": "Add explicit actor/policy update parity, then compose transition + critic + entropy + target updates in packet order."
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_entropy_update": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_one_entropy_update": report["measured"]["kernel_us_one_entropy_update"],
        "log_ent_coef_kernel_after": report["values"]["log_ent_coef_kernel_after"],
        "log_ent_coef_packet_after": report["values"]["log_ent_coef_packet_after"],
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1


def _transition_forward_from_parts(obs_actions: torch.Tensor, parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w0, b0, w2, b2, w4, b4 = parts
    z0 = _torch_linear(obs_actions, w0, b0, activation="linear")
    h0 = torch.relu(z0)
    z2 = _torch_linear(h0, w2, b2, activation="linear")
    h2 = torch.relu(z2)
    pred = _torch_linear(h2, w4, b4, activation="linear")
    return z0, h0, z2, h2, pred


def command_walker_explicit_transition_update(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")
    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        observations = _packet_tensor(packet, "replay_batch__observations", device)
        actions = _packet_tensor(packet, "replay_batch__actions", device)
        next_observations = _packet_tensor(packet, "replay_batch__next_observations", device)
        obs_actions = torch.cat([observations, actions], dim=1)
        parts = [
            _packet_tensor(packet, "before__transition__net__0__weight", device),
            _packet_tensor(packet, "before__transition__net__0__bias", device),
            _packet_tensor(packet, "before__transition__net__2__weight", device),
            _packet_tensor(packet, "before__transition__net__2__bias", device),
            _packet_tensor(packet, "before__transition__net__4__weight", device),
            _packet_tensor(packet, "before__transition__net__4__bias", device),
        ]
        after_parts = [
            _packet_tensor(packet, "after__transition__net__0__weight", device),
            _packet_tensor(packet, "after__transition__net__0__bias", device),
            _packet_tensor(packet, "after__transition__net__2__weight", device),
            _packet_tensor(packet, "after__transition__net__2__bias", device),
            _packet_tensor(packet, "after__transition__net__4__weight", device),
            _packet_tensor(packet, "after__transition__net__4__bias", device),
        ]
        if "before__transition_optimizer__state_0__exp_avg" in packet.files:
            before_m_parts = [
                _packet_tensor(packet, f"before__transition_optimizer__state_{idx}__exp_avg", device).flatten()
                for idx in range(6)
            ]
            before_v_parts = [
                _packet_tensor(packet, f"before__transition_optimizer__state_{idx}__exp_avg_sq", device).flatten()
                for idx in range(6)
            ]
            step_before = int(np.asarray(packet["before__transition_optimizer__state_0__step"]).reshape(-1)[0])
        else:
            before_m_parts = [torch.zeros_like(part).flatten() for part in parts]
            before_v_parts = [torch.zeros_like(part).flatten() for part in parts]
            step_before = 0
        after_m_parts = [
            _packet_tensor(packet, f"after__transition_optimizer__state_{idx}__exp_avg", device).flatten()
            for idx in range(6)
        ]
        after_v_parts = [
            _packet_tensor(packet, f"after__transition_optimizer__state_{idx}__exp_avg_sq", device).flatten()
            for idx in range(6)
        ]
        step_after_packet = int(np.asarray(packet["after__transition_optimizer__state_0__step"]).reshape(-1)[0])

    flat_initial, shapes, sizes = _flatten_transition_params(parts)
    flat_after_packet, _after_shapes, _after_sizes = _flatten_transition_params(after_parts)
    flat_m_before = torch.cat(before_m_parts).contiguous()
    flat_v_before = torch.cat(before_v_parts).contiguous()
    flat_m_after_packet = torch.cat(after_m_parts).contiguous()
    flat_v_after_packet = torch.cat(after_v_parts).contiguous()

    def explicit_grads(local_parts: list[torch.Tensor]) -> list[torch.Tensor]:
        w0, _b0, w2, _b2, w4, _b4 = local_parts
        z0, h0, z2, h2, pred = _transition_forward_from_parts(obs_actions, local_parts)
        dy4 = 2.0 * (pred - next_observations) / float(pred.numel())
        dy2 = dy4.matmul(w4) * (z2 > 0).to(torch.float32)
        dy0 = dy2.matmul(w2) * (z0 > 0).to(torch.float32)
        gw4, gb4 = _triton_linear_grad(h2, dy4, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b)
        gw2, gb2 = _triton_linear_grad(h0, dy2, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b)
        gw0, gb0 = _triton_linear_grad(obs_actions, dy0, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b)
        return [gw0, gb0, gw2, gb2, gw4, gb4]

    # Warm compile path.
    warm_grads = explicit_grads(parts)
    warm_flat_grad, _warm_shapes, _warm_sizes = _flatten_transition_params(warm_grads)
    warm_weight = flat_initial.clone()
    warm_m = flat_m_before.clone()
    warm_v = flat_v_before.clone()
    _triton_adam_update(warm_weight, warm_flat_grad, warm_m, warm_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=step_before + 1, block=args.block)
    torch.cuda.synchronize(device)

    weight_kernel = flat_initial.clone()
    m_kernel = flat_m_before.clone()
    v_kernel = flat_v_before.clone()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    grads = explicit_grads(parts)
    flat_grad_kernel, _grad_shapes, _grad_sizes = _flatten_transition_params(grads)
    _triton_adam_update(weight_kernel, flat_grad_kernel, m_kernel, v_kernel, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=step_before + 1, block=args.block)
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    # Reference tensor math with the same explicit gradients and Adam equation.
    z0_ref, h0_ref, z2_ref, h2_ref, pred_ref = _transition_forward_from_parts(obs_actions, parts)
    dy4_ref = 2.0 * (pred_ref - next_observations) / float(pred_ref.numel())
    dy2_ref = dy4_ref.matmul(parts[4]) * (z2_ref > 0).to(torch.float32)
    dy0_ref = dy2_ref.matmul(parts[2]) * (z0_ref > 0).to(torch.float32)
    ref_grads = [
        dy0_ref.t().matmul(obs_actions),
        dy0_ref.sum(dim=0),
        dy2_ref.t().matmul(h0_ref),
        dy2_ref.sum(dim=0),
        dy4_ref.t().matmul(h2_ref),
        dy4_ref.sum(dim=0),
    ]
    flat_grad_ref, _ref_shapes, _ref_sizes = _flatten_transition_params(ref_grads)
    weight_ref = flat_initial.clone()
    m_ref = flat_m_before.clone()
    v_ref = flat_v_before.clone()
    m_ref.mul_(args.beta1).add_(flat_grad_ref, alpha=1.0 - args.beta1)
    v_ref.mul_(args.beta2).addcmul_(flat_grad_ref, flat_grad_ref, value=1.0 - args.beta2)
    m_hat = m_ref / (1.0 - args.beta1 ** (step_before + 1))
    v_hat = v_ref / (1.0 - args.beta2 ** (step_before + 1))
    weight_ref.addcdiv_(m_hat, v_hat.sqrt().add(args.eps), value=-args.learning_rate)

    updated_parts_kernel = _split_flat(weight_kernel, shapes, sizes)
    updated_parts_ref = _split_flat(weight_ref, shapes, sizes)
    _z0k, _h0k, _z2k, _h2k, pred_kernel = _transition_forward_from_parts(obs_actions, updated_parts_kernel)
    _z0r, _h0r, _z2r, _h2r, pred_ref_after = _transition_forward_from_parts(obs_actions, updated_parts_ref)
    loss_before = torch.nn.functional.mse_loss(pred_ref, next_observations)
    loss_kernel_after = torch.nn.functional.mse_loss(pred_kernel, next_observations)
    loss_ref_after = torch.nn.functional.mse_loss(pred_ref_after, next_observations)

    deltas = {
        "grad": (flat_grad_ref - flat_grad_kernel).abs(),
        "weight": (weight_ref - weight_kernel).abs(),
        "m": (m_ref - m_kernel).abs(),
        "v": (v_ref - v_kernel).abs(),
        "prediction_after": (pred_ref_after - pred_kernel).abs(),
        "weight_vs_packet_after": (flat_after_packet - weight_kernel).abs(),
        "m_vs_packet_after": (flat_m_after_packet - m_kernel).abs(),
        "v_vs_packet_after": (flat_v_after_packet - v_kernel).abs(),
    }
    max_delta = max(float(delta.max().detach().cpu()) for delta in deltas.values())
    mean_delta = sum(float(delta.mean().detach().cpu()) for delta in deltas.values()) / len(deltas)
    report = {
        "format": "walker_explicit_transition_update_v1",
        "claim_boundary": (
            "One full explicit transition-model update on a real Walker packet: ReLU error transport, "
            "batch64 gradient accumulation for net.0/net.2/net.4, and explicit Adam arithmetic over all "
            "transition parameters. This replaces autograd/optimizer arithmetic for this transition update "
            "only. It does not yet replace actor/G/entropy updates or run as the full MuJoCo learner."
        ),
        "packet": str(packet_path),
        "batch_size": int(obs_actions.shape[0]),
        "transition_parameter_elements": int(flat_initial.numel()),
        "gpu": _gpu_properties(),
        "config": {
            "learning_rate": float(args.learning_rate),
            "beta1": float(args.beta1),
            "beta2": float(args.beta2),
            "eps": float(args.eps),
            "step_before": step_before,
            "step_after": step_before + 1,
            "step_after_packet": step_after_packet,
            "block": int(args.block),
            "block_o": int(args.block_o),
            "block_i": int(args.block_i),
            "block_b": int(args.block_b),
        },
        "measured": {
            "kernel_ms_one_full_transition_update": kernel_ms,
            "kernel_us_one_full_transition_update": 1000.0 * kernel_ms,
        },
        "losses": {
            "before": float(loss_before.detach().cpu()),
            "kernel_after": float(loss_kernel_after.detach().cpu()),
            "ref_after": float(loss_ref_after.detach().cpu()),
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance and step_after_packet == step_before + 1),
            "tolerance": float(args.tolerance),
        },
        "checksums": {
            "flat_grad_kernel_sum": float(flat_grad_kernel.sum().detach().cpu()),
            "flat_grad_ref_sum": float(flat_grad_ref.sum().detach().cpu()),
            "weight_kernel_sum": float(weight_kernel.sum().detach().cpu()),
            "weight_ref_sum": float(weight_ref.sum().detach().cpu()),
            "weight_packet_after_sum": float(flat_after_packet.sum().detach().cpu()),
            "m_packet_after_sum": float(flat_m_after_packet.sum().detach().cpu()),
            "v_packet_after_sum": float(flat_v_after_packet.sum().detach().cpu()),
        },
        "next_bridge": "Compose transition + critic + actor + entropy + target updates in the frozen packet order."
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_transition_update": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_one_full_transition_update": report["measured"]["kernel_us_one_full_transition_update"],
        "loss_before": report["losses"]["before"],
        "loss_kernel_after": report["losses"]["kernel_after"],
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1


def command_walker_explicit_packet_suite(args: argparse.Namespace) -> int:
    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = packet_path.stem

    steps: list[tuple[str, argparse.Namespace, object]] = [
        ("transition", argparse.Namespace(
            packet=str(packet_path), learning_rate=args.learning_rate, beta1=args.beta1, beta2=args.beta2,
            eps=args.eps, block=args.block, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
            tolerance=args.tolerance, output=str(out_dir / f"{stem}_transition.json"),
        ), command_walker_explicit_transition_update),
        ("entropy", argparse.Namespace(
            packet=str(packet_path), learning_rate=args.learning_rate, beta1=args.beta1, beta2=args.beta2,
            eps=args.eps, target_entropy=args.target_entropy, block=args.block, tolerance=args.tolerance,
            output=str(out_dir / f"{stem}_entropy.json"),
        ), command_walker_explicit_entropy_update),
        ("critic_qf0", argparse.Namespace(
            packet=str(packet_path), head="qf0", learning_rate=args.learning_rate, beta1=args.beta1, beta2=args.beta2,
            eps=args.eps, discount=args.discount, loss_scale=0.5, policy_output_tanh=False,
            cached_target_actions=False, cached_target_q=True, twin_min_target=False, entropy_target=False,
            entropy_source="cached", transition_coupling_target=False, transition_coupling=0.05,
            block=args.block, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
            tolerance=args.tolerance, output=str(out_dir / f"{stem}_critic_qf0.json"),
        ), command_walker_explicit_critic_update),
        ("critic_qf1", argparse.Namespace(
            packet=str(packet_path), head="qf1", learning_rate=args.learning_rate, beta1=args.beta1, beta2=args.beta2,
            eps=args.eps, discount=args.discount, loss_scale=0.5, policy_output_tanh=False,
            cached_target_actions=False, cached_target_q=True, twin_min_target=False, entropy_target=False,
            entropy_source="cached", transition_coupling_target=False, transition_coupling=0.05,
            block=args.block, block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
            tolerance=args.tolerance, output=str(out_dir / f"{stem}_critic_qf1.json"),
        ), command_walker_explicit_critic_update),
        ("actor", argparse.Namespace(
            packet=str(packet_path), learning_rate=args.learning_rate, beta1=args.beta1, beta2=args.beta2,
            eps=args.eps, policy_samples=args.policy_samples, block=args.block, block_o=args.block_o,
            block_i=args.block_i, block_b=args.block_b, tolerance=args.tolerance,
            output=str(out_dir / f"{stem}_actor.json"),
        ), command_walker_explicit_actor_update),
        ("target", argparse.Namespace(
            packet=str(packet_path), target_rate=args.target_rate, block=args.block, tolerance=args.tolerance,
            output=str(out_dir / f"{stem}_target.json"),
        ), command_walker_explicit_packet_target_update),
    ]

    records = []
    for name, step_args, func in steps:
        code = int(func(step_args))
        artifact = Path(step_args.output)
        with artifact.open("r", encoding="ascii") as handle:
            report = json.load(handle)
        records.append({
            "name": name,
            "artifact": str(artifact),
            "return_code": code,
            "passed": bool(report.get("parity", {}).get("passed", False)),
            "max_abs_delta": float(report.get("parity", {}).get("max_abs_delta", float("nan"))),
        })

    passed = all(record["passed"] and record["return_code"] == 0 for record in records)
    suite = {
        "format": "walker_explicit_packet_update_suite_v1",
        "claim_boundary": (
            "Runs the explicit packet-level primitives for one frozen Walker update packet in software update order: "
            "transition, entropy, both critic/G heads, actor/policy, and target slow-copy. Each primitive compares "
            "against the packet after-state where applicable. This is still a suite of role primitives, not one fused "
            "persistent GPU learner loop and not a GDS claim."
        ),
        "packet": str(packet_path),
        "ordered_steps": records,
        "parity": {
            "passed": passed,
            "max_abs_delta": max(record["max_abs_delta"] for record in records),
            "tolerance": float(args.tolerance),
        },
        "next_bridge": "Fuse these explicit primitives into one stateful packet runner, then replace the CUDA autograd MuJoCo learner loop."
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(suite, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_packet_suite": str(output),
        "passed": passed,
        "max_abs_delta": suite["parity"]["max_abs_delta"],
        "steps": len(records),
    }), flush=True)
    return 0 if passed else 1


def _packet_optimizer_vector(
    packet: np.lib.npyio.NpzFile,
    prefix: str,
    count: int,
    parts: list[torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if f"before__{prefix}_optimizer__state_0__exp_avg" in packet.files:
        m_parts = [
            _packet_tensor(packet, f"before__{prefix}_optimizer__state_{idx}__exp_avg", device).flatten()
            for idx in range(count)
        ]
        v_parts = [
            _packet_tensor(packet, f"before__{prefix}_optimizer__state_{idx}__exp_avg_sq", device).flatten()
            for idx in range(count)
        ]
        step = int(np.asarray(packet[f"before__{prefix}_optimizer__state_0__step"]).reshape(-1)[0])
    else:
        m_parts = [torch.zeros_like(part).flatten() for part in parts]
        v_parts = [torch.zeros_like(part).flatten() for part in parts]
        step = 0
    return torch.cat(m_parts).contiguous(), torch.cat(v_parts).contiguous(), step


def _packet_after_optimizer_vector(
    packet: np.lib.npyio.NpzFile,
    prefix: str,
    count: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    m_parts = [
        _packet_tensor(packet, f"after__{prefix}_optimizer__state_{idx}__exp_avg", device).flatten()
        for idx in range(count)
    ]
    v_parts = [
        _packet_tensor(packet, f"after__{prefix}_optimizer__state_{idx}__exp_avg_sq", device).flatten()
        for idx in range(count)
    ]
    step = int(np.asarray(packet[f"after__{prefix}_optimizer__state_0__step"]).reshape(-1)[0])
    return torch.cat(m_parts).contiguous(), torch.cat(v_parts).contiguous(), step


def command_walker_explicit_fused_packet(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    packet_path = Path(args.packet)
    if not packet_path.is_absolute():
        packet_path = ROOT / packet_path
    if not packet_path.exists():
        raise SystemExit(f"missing forced Walker packet: {packet_path}")

    device = torch.device("cuda")
    with np.load(packet_path, allow_pickle=False) as packet:
        observations = _packet_tensor(packet, "replay_batch__observations", device)
        actions = _packet_tensor(packet, "replay_batch__actions", device)
        next_observations = _packet_tensor(packet, "replay_batch__next_observations", device)
        obs_actions = torch.cat([observations, actions], dim=1)
        cached_target_q = _packet_tensor(packet, "cached__target_q_real_successor", device)
        cached_raw_actions = _packet_tensor(packet, "cached__variational_policy_raw_actions", device)
        cached_actor_loss = _packet_tensor(packet, "cached__variational_policy_loss", device).reshape(1)
        cached_entropy_log_prob = _packet_tensor(packet, "cached__entropy_log_prob", device)
        meta = json.loads(str(packet["meta_json"]))

        transition_parts = [
            _packet_tensor(packet, "before__transition__net__0__weight", device),
            _packet_tensor(packet, "before__transition__net__0__bias", device),
            _packet_tensor(packet, "before__transition__net__2__weight", device),
            _packet_tensor(packet, "before__transition__net__2__bias", device),
            _packet_tensor(packet, "before__transition__net__4__weight", device),
            _packet_tensor(packet, "before__transition__net__4__bias", device),
        ]
        transition_after_packet = [
            _packet_tensor(packet, "after__transition__net__0__weight", device),
            _packet_tensor(packet, "after__transition__net__0__bias", device),
            _packet_tensor(packet, "after__transition__net__2__weight", device),
            _packet_tensor(packet, "after__transition__net__2__bias", device),
            _packet_tensor(packet, "after__transition__net__4__weight", device),
            _packet_tensor(packet, "after__transition__net__4__bias", device),
        ]
        qf0_parts = [
            _packet_tensor(packet, "before__critic__qf0__0__weight", device),
            _packet_tensor(packet, "before__critic__qf0__0__bias", device),
            _packet_tensor(packet, "before__critic__qf0__2__weight", device),
            _packet_tensor(packet, "before__critic__qf0__2__bias", device),
            _packet_tensor(packet, "before__critic__qf0__4__weight", device),
            _packet_tensor(packet, "before__critic__qf0__4__bias", device),
        ]
        qf1_parts = [
            _packet_tensor(packet, "before__critic__qf1__0__weight", device),
            _packet_tensor(packet, "before__critic__qf1__0__bias", device),
            _packet_tensor(packet, "before__critic__qf1__2__weight", device),
            _packet_tensor(packet, "before__critic__qf1__2__bias", device),
            _packet_tensor(packet, "before__critic__qf1__4__weight", device),
            _packet_tensor(packet, "before__critic__qf1__4__bias", device),
        ]
        qf0_after_packet = [
            _packet_tensor(packet, "after__critic__qf0__0__weight", device),
            _packet_tensor(packet, "after__critic__qf0__0__bias", device),
            _packet_tensor(packet, "after__critic__qf0__2__weight", device),
            _packet_tensor(packet, "after__critic__qf0__2__bias", device),
            _packet_tensor(packet, "after__critic__qf0__4__weight", device),
            _packet_tensor(packet, "after__critic__qf0__4__bias", device),
        ]
        qf1_after_packet = [
            _packet_tensor(packet, "after__critic__qf1__0__weight", device),
            _packet_tensor(packet, "after__critic__qf1__0__bias", device),
            _packet_tensor(packet, "after__critic__qf1__2__weight", device),
            _packet_tensor(packet, "after__critic__qf1__2__bias", device),
            _packet_tensor(packet, "after__critic__qf1__4__weight", device),
            _packet_tensor(packet, "after__critic__qf1__4__bias", device),
        ]
        actor_parts = [
            _packet_tensor(packet, "before__actor__latent_pi__0__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__0__bias", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__weight", device),
            _packet_tensor(packet, "before__actor__latent_pi__2__bias", device),
            _packet_tensor(packet, "before__actor__mu__weight", device),
            _packet_tensor(packet, "before__actor__mu__bias", device),
            _packet_tensor(packet, "before__actor__log_std__weight", device),
            _packet_tensor(packet, "before__actor__log_std__bias", device),
        ]
        actor_after_packet = [
            _packet_tensor(packet, "after__actor__latent_pi__0__weight", device),
            _packet_tensor(packet, "after__actor__latent_pi__0__bias", device),
            _packet_tensor(packet, "after__actor__latent_pi__2__weight", device),
            _packet_tensor(packet, "after__actor__latent_pi__2__bias", device),
            _packet_tensor(packet, "after__actor__mu__weight", device),
            _packet_tensor(packet, "after__actor__mu__bias", device),
            _packet_tensor(packet, "after__actor__log_std__weight", device),
            _packet_tensor(packet, "after__actor__log_std__bias", device),
        ]
        target_before_parts = [_packet_tensor(packet, key, device) for key in _critic_param_keys("before__critic_target")]
        target_after_packet_parts = [_packet_tensor(packet, key, device) for key in _critic_param_keys("after__critic_target")]

        transition_m, transition_v, transition_step = _packet_optimizer_vector(packet, "transition", 6, transition_parts, device)
        qf0_m, qf0_v, qf0_step = _packet_optimizer_vector(packet, "critic", 6, qf0_parts, device)
        # qf1 starts at critic optimizer state offset 6, so load manually.
        if "before__critic_optimizer__state_6__exp_avg" in packet.files:
            qf1_m = torch.cat([_packet_tensor(packet, f"before__critic_optimizer__state_{idx}__exp_avg", device).flatten() for idx in range(6, 12)]).contiguous()
            qf1_v = torch.cat([_packet_tensor(packet, f"before__critic_optimizer__state_{idx}__exp_avg_sq", device).flatten() for idx in range(6, 12)]).contiguous()
            qf1_step = int(np.asarray(packet["before__critic_optimizer__state_6__step"]).reshape(-1)[0])
        else:
            qf1_m = torch.cat([torch.zeros_like(part).flatten() for part in qf1_parts]).contiguous()
            qf1_v = torch.cat([torch.zeros_like(part).flatten() for part in qf1_parts]).contiguous()
            qf1_step = 0
        actor_m, actor_v, actor_step = _packet_optimizer_vector(packet, "actor", 8, actor_parts, device)
        transition_m_after_packet, transition_v_after_packet, transition_step_after_packet = _packet_after_optimizer_vector(packet, "transition", 6, device)
        critic_m_after_packet = torch.cat([_packet_tensor(packet, f"after__critic_optimizer__state_{idx}__exp_avg", device).flatten() for idx in range(12)]).contiguous()
        critic_v_after_packet = torch.cat([_packet_tensor(packet, f"after__critic_optimizer__state_{idx}__exp_avg_sq", device).flatten() for idx in range(12)]).contiguous()
        actor_m_after_packet, actor_v_after_packet, actor_step_after_packet = _packet_after_optimizer_vector(packet, "actor", 8, device)
        log_ent_coef = _packet_tensor(packet, "before__log_ent_coef", device).reshape(1)
        if "before__entropy_optimizer__state_0__exp_avg" in packet.files:
            entropy_m = _packet_tensor(packet, "before__entropy_optimizer__state_0__exp_avg", device).reshape(1)
            entropy_v = _packet_tensor(packet, "before__entropy_optimizer__state_0__exp_avg_sq", device).reshape(1)
            entropy_step = int(np.asarray(packet["before__entropy_optimizer__state_0__step"]).reshape(-1)[0])
        else:
            entropy_m = torch.zeros_like(log_ent_coef)
            entropy_v = torch.zeros_like(log_ent_coef)
            entropy_step = 0
        log_ent_coef_after_packet = _packet_tensor(packet, "after__log_ent_coef", device).reshape(1)
        entropy_m_after_packet = _packet_tensor(packet, "after__entropy_optimizer__state_0__exp_avg", device).reshape(1)
        entropy_v_after_packet = _packet_tensor(packet, "after__entropy_optimizer__state_0__exp_avg_sq", device).reshape(1)
        entropy_step_after_packet = int(np.asarray(packet["after__entropy_optimizer__state_0__step"]).reshape(-1)[0])

    policy_samples = int(meta.get("policy_samples", args.policy_samples))
    ent_coef_before = float(meta.get("ent_coef_before", 1.0))
    target_entropy = float(meta.get("target_entropy", args.target_entropy))
    tau = float(meta.get("target_rate", args.target_rate))
    started = torch.cuda.Event(enable_timing=True)
    ended = torch.cuda.Event(enable_timing=True)
    started.record()

    transition_flat, transition_shapes, transition_sizes = _flatten_transition_params(transition_parts)
    transition_grads, _transition_pred, transition_loss = _explicit_mlp3_mse_grads(
        obs_actions, next_observations, transition_parts,
        block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
    )
    transition_grad_flat, _ts, _tz = _flatten_transition_params(transition_grads)
    _triton_adam_update(transition_flat, transition_grad_flat, transition_m, transition_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=transition_step + 1, block=args.block)
    transition_parts = _split_flat(transition_flat, transition_shapes, transition_sizes)

    entropy_grad = -(cached_entropy_log_prob + target_entropy).mean().reshape(1)
    _triton_adam_update(log_ent_coef, entropy_grad, entropy_m, entropy_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=entropy_step + 1, block=args.block)

    qf0_flat, qf0_shapes, qf0_sizes = _flatten_transition_params(qf0_parts)
    qf0_grads, _q0_before, qf0_loss = _explicit_mlp3_mse_grads(
        obs_actions, cached_target_q, qf0_parts,
        block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
    )
    qf0_grad_flat, _q0s, _q0z = _flatten_transition_params(qf0_grads)
    qf0_grad_flat = qf0_grad_flat * 0.5
    _triton_adam_update(qf0_flat, qf0_grad_flat, qf0_m, qf0_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=qf0_step + 1, block=args.block)
    qf0_parts = _split_flat(qf0_flat, qf0_shapes, qf0_sizes)

    qf1_flat, qf1_shapes, qf1_sizes = _flatten_transition_params(qf1_parts)
    qf1_grads, _q1_before, qf1_loss = _explicit_mlp3_mse_grads(
        obs_actions, cached_target_q, qf1_parts,
        block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
    )
    qf1_grad_flat, _q1s, _q1z = _flatten_transition_params(qf1_grads)
    qf1_grad_flat = qf1_grad_flat * 0.5
    _triton_adam_update(qf1_flat, qf1_grad_flat, qf1_m, qf1_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=qf1_step + 1, block=args.block)
    qf1_parts = _split_flat(qf1_flat, qf1_shapes, qf1_sizes)

    actor_flat, actor_shapes, actor_sizes = _flatten_transition_params(actor_parts)
    actor_grads, actor_loss, _actor_log_prob = _explicit_actor_variational_grads(
        observations, cached_raw_actions, actor_parts, qf0_parts, qf1_parts,
        ent_coef=ent_coef_before, policy_samples=policy_samples,
        block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
    )
    actor_grad_flat, _as, _az = _flatten_transition_params(actor_grads)
    _triton_adam_update(actor_flat, actor_grad_flat, actor_m, actor_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=actor_step + 1, block=args.block)
    actor_parts = _split_flat(actor_flat, actor_shapes, actor_sizes)

    live_critic_flat = torch.cat([qf0_flat, qf1_flat]).contiguous()
    target_flat, _target_shapes, _target_sizes = _flatten_transition_params(target_before_parts)
    _triton_slowcopy(live_critic_flat, target_flat, tau, block=args.block)
    ended.record()
    torch.cuda.synchronize(device)
    fused_ms = float(started.elapsed_time(ended))

    transition_after_flat, _a, _b = _flatten_transition_params(transition_after_packet)
    qf0_after_flat, _a, _b = _flatten_transition_params(qf0_after_packet)
    qf1_after_flat, _a, _b = _flatten_transition_params(qf1_after_packet)
    actor_after_flat, _a, _b = _flatten_transition_params(actor_after_packet)
    target_after_flat, _a, _b = _flatten_transition_params(target_after_packet_parts)
    critic_m_after_live = torch.cat([qf0_m, qf1_m]).contiguous()
    critic_v_after_live = torch.cat([qf0_v, qf1_v]).contiguous()

    deltas = {
        "transition_weight": (transition_after_flat - transition_flat).abs(),
        "transition_m": (transition_m_after_packet - transition_m).abs(),
        "transition_v": (transition_v_after_packet - transition_v).abs(),
        "entropy_weight": (log_ent_coef_after_packet - log_ent_coef).abs(),
        "entropy_m": (entropy_m_after_packet - entropy_m).abs(),
        "entropy_v": (entropy_v_after_packet - entropy_v).abs(),
        "critic_qf0_weight": (qf0_after_flat - qf0_flat).abs(),
        "critic_qf1_weight": (qf1_after_flat - qf1_flat).abs(),
        "critic_m": (critic_m_after_packet - critic_m_after_live).abs(),
        "critic_v": (critic_v_after_packet - critic_v_after_live).abs(),
        "actor_weight": (actor_after_flat - actor_flat).abs(),
        "actor_m": (actor_m_after_packet - actor_m).abs(),
        "actor_v": (actor_v_after_packet - actor_v).abs(),
        "target_weight": (target_after_flat - target_flat).abs(),
        "actor_loss": (actor_loss.reshape(1) - cached_actor_loss).abs(),
    }
    step_ok = (
        transition_step_after_packet == transition_step + 1
        and entropy_step_after_packet == entropy_step + 1
        and actor_step_after_packet == actor_step + 1
    )
    max_delta_by_name = {name: float(delta.max().detach().cpu()) for name, delta in deltas.items()}
    max_delta = max(max_delta_by_name.values())
    mean_delta = sum(float(delta.mean().detach().cpu()) for delta in deltas.values()) / len(deltas)
    report = {
        "format": "walker_explicit_fused_packet_runner_v1",
        "claim_boundary": (
            "One fused stateful explicit runner for a frozen Walker update packet. It loads packet before-state "
            "into live tensors, mutates transition, entropy, both critic heads, actor, and target state in the "
            "software update order, and compares the composed live after-state to the packet after-state. This is "
            "packet-bound software/GPU bridge evidence, not a persistent MuJoCo learner loop and not GDS."
        ),
        "packet": str(packet_path),
        "gpu": _gpu_properties(),
        "config": {
            "learning_rate": float(args.learning_rate),
            "beta1": float(args.beta1),
            "beta2": float(args.beta2),
            "eps": float(args.eps),
            "target_rate": tau,
            "target_entropy": target_entropy,
            "policy_samples": policy_samples,
            "batch_size": int(observations.shape[0]),
            "block": int(args.block),
            "block_o": int(args.block_o),
            "block_i": int(args.block_i),
            "block_b": int(args.block_b),
        },
        "measured": {
            "fused_packet_ms": fused_ms,
            "fused_packet_us": 1000.0 * fused_ms,
        },
        "losses": {
            "transition": float(transition_loss.detach().cpu()),
            "critic_qf0": float(qf0_loss.detach().cpu()),
            "critic_qf1": float(qf1_loss.detach().cpu()),
            "actor": float(actor_loss.detach().cpu()),
            "actor_cached_packet": float(cached_actor_loss.detach().cpu()[0]),
        },
        "parity": {
            "passed": bool(max_delta <= args.tolerance and step_ok),
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "max_abs_delta_by_name": max_delta_by_name,
            "step_ok": bool(step_ok),
            "tolerance": float(args.tolerance),
        },
        "next_bridge": "Use this fused stateful packet runner as the update core inside the GPU Walker learning loop."
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_fused_packet": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "fused_packet_us": report["measured"]["fused_packet_us"],
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1


def _adaptive_packet_keys(packet: np.lib.npyio.NpzFile, prefix: str) -> list[str]:
    keys = []
    for key in packet.files:
        if key.startswith(prefix) and key != "meta_json":
            if any(part in key for part in (
                "__actor__", "__critic__", "__critic_target__", "__transition__",
                "__actor_optimizer__", "__critic_optimizer__", "__transition_optimizer__",
                "__entropy_optimizer__", "__log_ent_coef",
            )):
                keys.append(key)
    return sorted(keys)


def command_walker_packet_continuity(args: argparse.Namespace) -> int:
    paths = sorted(Path.cwd().glob(args.packet_glob))
    if not paths:
        paths = sorted(ROOT.glob(args.packet_glob))
    if len(paths) < 2:
        raise SystemExit(f"need at least two packets for continuity audit, got {len(paths)} from {args.packet_glob!r}")
    pair_records = []
    global_max = 0.0
    for left, right in zip(paths[:-1], paths[1:]):
        with np.load(left, allow_pickle=False) as left_packet, np.load(right, allow_pickle=False) as right_packet:
            left_keys = _adaptive_packet_keys(left_packet, "after__")
            max_delta = 0.0
            worst = None
            missing = []
            compared = 0
            for left_key in left_keys:
                right_key = "before__" + left_key.removeprefix("after__")
                if right_key not in right_packet.files:
                    missing.append(right_key)
                    continue
                left_value = np.asarray(left_packet[left_key])
                right_value = np.asarray(right_packet[right_key])
                delta = float(np.max(np.abs(left_value.astype(np.float64) - right_value.astype(np.float64)))) if left_value.size else 0.0
                compared += 1
                if delta > max_delta:
                    max_delta = delta
                    worst = f"{left_key} -> {right_key}"
            global_max = max(global_max, max_delta)
            pair_records.append({
                "left": str(left),
                "right": str(right),
                "compared_fields": compared,
                "missing_fields": missing,
                "max_abs_delta": max_delta,
                "worst_field": worst,
                "passed": bool(max_delta <= args.tolerance and not missing),
            })
    passed = all(record["passed"] for record in pair_records)
    report = {
        "format": "walker_forced_packet_adaptive_state_continuity_v1",
        "claim_boundary": (
            "Compares adaptive after-state fields from each frozen Walker packet to adaptive before-state fields "
            "of the next packet. This verifies packet stream continuity for weights, optimizer state, target state, "
            "and entropy state. It does not execute the updates itself and is not a learner-loop claim."
        ),
        "packet_glob": args.packet_glob,
        "pairs": pair_records,
        "parity": {
            "passed": passed,
            "max_abs_delta": global_max,
            "tolerance": float(args.tolerance),
        },
        "next_bridge": "Run the fused explicit packet update repeatedly over this continuous packet stream without reloading before-state."
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_packet_continuity": str(output),
        "passed": passed,
        "pairs": len(pair_records),
        "max_abs_delta": global_max,
    }), flush=True)
    return 0 if passed else 1


def command_walker_explicit_stream_packets(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")

    paths = sorted(Path.cwd().glob(args.packet_glob))
    if not paths:
        paths = sorted(ROOT.glob(args.packet_glob))
    if not paths:
        raise SystemExit(f"no packets matched {args.packet_glob!r}")

    device = torch.device("cuda")
    with np.load(paths[0], allow_pickle=False) as first:
        transition_parts = [
            _packet_tensor(first, "before__transition__net__0__weight", device),
            _packet_tensor(first, "before__transition__net__0__bias", device),
            _packet_tensor(first, "before__transition__net__2__weight", device),
            _packet_tensor(first, "before__transition__net__2__bias", device),
            _packet_tensor(first, "before__transition__net__4__weight", device),
            _packet_tensor(first, "before__transition__net__4__bias", device),
        ]
        qf0_parts = [
            _packet_tensor(first, "before__critic__qf0__0__weight", device),
            _packet_tensor(first, "before__critic__qf0__0__bias", device),
            _packet_tensor(first, "before__critic__qf0__2__weight", device),
            _packet_tensor(first, "before__critic__qf0__2__bias", device),
            _packet_tensor(first, "before__critic__qf0__4__weight", device),
            _packet_tensor(first, "before__critic__qf0__4__bias", device),
        ]
        qf1_parts = [
            _packet_tensor(first, "before__critic__qf1__0__weight", device),
            _packet_tensor(first, "before__critic__qf1__0__bias", device),
            _packet_tensor(first, "before__critic__qf1__2__weight", device),
            _packet_tensor(first, "before__critic__qf1__2__bias", device),
            _packet_tensor(first, "before__critic__qf1__4__weight", device),
            _packet_tensor(first, "before__critic__qf1__4__bias", device),
        ]
        actor_parts = [
            _packet_tensor(first, "before__actor__latent_pi__0__weight", device),
            _packet_tensor(first, "before__actor__latent_pi__0__bias", device),
            _packet_tensor(first, "before__actor__latent_pi__2__weight", device),
            _packet_tensor(first, "before__actor__latent_pi__2__bias", device),
            _packet_tensor(first, "before__actor__mu__weight", device),
            _packet_tensor(first, "before__actor__mu__bias", device),
            _packet_tensor(first, "before__actor__log_std__weight", device),
            _packet_tensor(first, "before__actor__log_std__bias", device),
        ]
        target_parts = [_packet_tensor(first, key, device) for key in _critic_param_keys("before__critic_target")]
        transition_m, transition_v, transition_step = _packet_optimizer_vector(first, "transition", 6, transition_parts, device)
        qf0_m, qf0_v, qf0_step = _packet_optimizer_vector(first, "critic", 6, qf0_parts, device)
        if "before__critic_optimizer__state_6__exp_avg" in first.files:
            qf1_m = torch.cat([_packet_tensor(first, f"before__critic_optimizer__state_{idx}__exp_avg", device).flatten() for idx in range(6, 12)]).contiguous()
            qf1_v = torch.cat([_packet_tensor(first, f"before__critic_optimizer__state_{idx}__exp_avg_sq", device).flatten() for idx in range(6, 12)]).contiguous()
            qf1_step = int(np.asarray(first["before__critic_optimizer__state_6__step"]).reshape(-1)[0])
        else:
            qf1_m = torch.cat([torch.zeros_like(part).flatten() for part in qf1_parts]).contiguous()
            qf1_v = torch.cat([torch.zeros_like(part).flatten() for part in qf1_parts]).contiguous()
            qf1_step = 0
        actor_m, actor_v, actor_step = _packet_optimizer_vector(first, "actor", 8, actor_parts, device)
        log_ent_coef = _packet_tensor(first, "before__log_ent_coef", device).reshape(1)
        if "before__entropy_optimizer__state_0__exp_avg" in first.files:
            entropy_m = _packet_tensor(first, "before__entropy_optimizer__state_0__exp_avg", device).reshape(1)
            entropy_v = _packet_tensor(first, "before__entropy_optimizer__state_0__exp_avg_sq", device).reshape(1)
            entropy_step = int(np.asarray(first["before__entropy_optimizer__state_0__step"]).reshape(-1)[0])
        else:
            entropy_m = torch.zeros_like(log_ent_coef)
            entropy_v = torch.zeros_like(log_ent_coef)
            entropy_step = 0

    stream_started = torch.cuda.Event(enable_timing=True)
    stream_ended = torch.cuda.Event(enable_timing=True)
    stream_started.record()
    records = []
    for packet_index, packet_path in enumerate(paths):
        with np.load(packet_path, allow_pickle=False) as packet:
            observations = _packet_tensor(packet, "replay_batch__observations", device)
            actions = _packet_tensor(packet, "replay_batch__actions", device)
            next_observations = _packet_tensor(packet, "replay_batch__next_observations", device)
            obs_actions = torch.cat([observations, actions], dim=1)
            cached_target_q = _packet_tensor(packet, "cached__target_q_real_successor", device)
            cached_raw_actions = _packet_tensor(packet, "cached__variational_policy_raw_actions", device)
            cached_actor_loss = _packet_tensor(packet, "cached__variational_policy_loss", device).reshape(1)
            cached_entropy_log_prob = _packet_tensor(packet, "cached__entropy_log_prob", device)
            meta = json.loads(str(packet["meta_json"]))
            transition_after_packet = [
                _packet_tensor(packet, "after__transition__net__0__weight", device),
                _packet_tensor(packet, "after__transition__net__0__bias", device),
                _packet_tensor(packet, "after__transition__net__2__weight", device),
                _packet_tensor(packet, "after__transition__net__2__bias", device),
                _packet_tensor(packet, "after__transition__net__4__weight", device),
                _packet_tensor(packet, "after__transition__net__4__bias", device),
            ]
            qf0_after_packet = [
                _packet_tensor(packet, "after__critic__qf0__0__weight", device),
                _packet_tensor(packet, "after__critic__qf0__0__bias", device),
                _packet_tensor(packet, "after__critic__qf0__2__weight", device),
                _packet_tensor(packet, "after__critic__qf0__2__bias", device),
                _packet_tensor(packet, "after__critic__qf0__4__weight", device),
                _packet_tensor(packet, "after__critic__qf0__4__bias", device),
            ]
            qf1_after_packet = [
                _packet_tensor(packet, "after__critic__qf1__0__weight", device),
                _packet_tensor(packet, "after__critic__qf1__0__bias", device),
                _packet_tensor(packet, "after__critic__qf1__2__weight", device),
                _packet_tensor(packet, "after__critic__qf1__2__bias", device),
                _packet_tensor(packet, "after__critic__qf1__4__weight", device),
                _packet_tensor(packet, "after__critic__qf1__4__bias", device),
            ]
            actor_after_packet = [
                _packet_tensor(packet, "after__actor__latent_pi__0__weight", device),
                _packet_tensor(packet, "after__actor__latent_pi__0__bias", device),
                _packet_tensor(packet, "after__actor__latent_pi__2__weight", device),
                _packet_tensor(packet, "after__actor__latent_pi__2__bias", device),
                _packet_tensor(packet, "after__actor__mu__weight", device),
                _packet_tensor(packet, "after__actor__mu__bias", device),
                _packet_tensor(packet, "after__actor__log_std__weight", device),
                _packet_tensor(packet, "after__actor__log_std__bias", device),
            ]
            target_after_packet_parts = [_packet_tensor(packet, key, device) for key in _critic_param_keys("after__critic_target")]
            transition_m_after_packet, transition_v_after_packet, transition_step_after_packet = _packet_after_optimizer_vector(packet, "transition", 6, device)
            critic_m_after_packet = torch.cat([_packet_tensor(packet, f"after__critic_optimizer__state_{idx}__exp_avg", device).flatten() for idx in range(12)]).contiguous()
            critic_v_after_packet = torch.cat([_packet_tensor(packet, f"after__critic_optimizer__state_{idx}__exp_avg_sq", device).flatten() for idx in range(12)]).contiguous()
            actor_m_after_packet, actor_v_after_packet, actor_step_after_packet = _packet_after_optimizer_vector(packet, "actor", 8, device)
            log_ent_coef_after_packet = _packet_tensor(packet, "after__log_ent_coef", device).reshape(1)
            entropy_m_after_packet = _packet_tensor(packet, "after__entropy_optimizer__state_0__exp_avg", device).reshape(1)
            entropy_v_after_packet = _packet_tensor(packet, "after__entropy_optimizer__state_0__exp_avg_sq", device).reshape(1)
            entropy_step_after_packet = int(np.asarray(packet["after__entropy_optimizer__state_0__step"]).reshape(-1)[0])

        policy_samples = int(meta.get("policy_samples", args.policy_samples))
        target_entropy = float(meta.get("target_entropy", args.target_entropy))
        tau = float(meta.get("target_rate", args.target_rate))
        ent_coef_before = float(torch.exp(log_ent_coef.detach()).cpu()[0])

        transition_flat, transition_shapes, transition_sizes = _flatten_transition_params(transition_parts)
        transition_grads, _transition_pred, transition_loss = _explicit_mlp3_mse_grads(
            obs_actions, next_observations, transition_parts,
            block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
        )
        transition_grad_flat, _ts, _tz = _flatten_transition_params(transition_grads)
        _triton_adam_update(transition_flat, transition_grad_flat, transition_m, transition_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=transition_step + 1, block=args.block)
        transition_step += 1
        transition_parts = _split_flat(transition_flat, transition_shapes, transition_sizes)

        entropy_grad = -(cached_entropy_log_prob + target_entropy).mean().reshape(1)
        _triton_adam_update(log_ent_coef, entropy_grad, entropy_m, entropy_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=entropy_step + 1, block=args.block)
        entropy_step += 1

        qf0_flat, qf0_shapes, qf0_sizes = _flatten_transition_params(qf0_parts)
        qf0_grads, _q0_before, qf0_loss = _explicit_mlp3_mse_grads(
            obs_actions, cached_target_q, qf0_parts,
            block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
        )
        qf0_grad_flat, _q0s, _q0z = _flatten_transition_params(qf0_grads)
        qf0_grad_flat = qf0_grad_flat * 0.5
        _triton_adam_update(qf0_flat, qf0_grad_flat, qf0_m, qf0_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=qf0_step + 1, block=args.block)
        qf0_step += 1
        qf0_parts = _split_flat(qf0_flat, qf0_shapes, qf0_sizes)

        qf1_flat, qf1_shapes, qf1_sizes = _flatten_transition_params(qf1_parts)
        qf1_grads, _q1_before, qf1_loss = _explicit_mlp3_mse_grads(
            obs_actions, cached_target_q, qf1_parts,
            block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
        )
        qf1_grad_flat, _q1s, _q1z = _flatten_transition_params(qf1_grads)
        qf1_grad_flat = qf1_grad_flat * 0.5
        _triton_adam_update(qf1_flat, qf1_grad_flat, qf1_m, qf1_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=qf1_step + 1, block=args.block)
        qf1_step += 1
        qf1_parts = _split_flat(qf1_flat, qf1_shapes, qf1_sizes)

        actor_flat, actor_shapes, actor_sizes = _flatten_transition_params(actor_parts)
        actor_grads, actor_loss, _actor_log_prob = _explicit_actor_variational_grads(
            observations, cached_raw_actions, actor_parts, qf0_parts, qf1_parts,
            ent_coef=ent_coef_before, policy_samples=policy_samples,
            block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
        )
        actor_grad_flat, _as, _az = _flatten_transition_params(actor_grads)
        _triton_adam_update(actor_flat, actor_grad_flat, actor_m, actor_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=actor_step + 1, block=args.block)
        actor_step += 1
        actor_parts = _split_flat(actor_flat, actor_shapes, actor_sizes)

        live_critic_flat = torch.cat([qf0_flat, qf1_flat]).contiguous()
        target_flat, target_shapes, target_sizes = _flatten_transition_params(target_parts)
        _triton_slowcopy(live_critic_flat, target_flat, tau, block=args.block)
        target_parts = _split_flat(target_flat, target_shapes, target_sizes)

        transition_after_flat, _a, _b = _flatten_transition_params(transition_after_packet)
        qf0_after_flat, _a, _b = _flatten_transition_params(qf0_after_packet)
        qf1_after_flat, _a, _b = _flatten_transition_params(qf1_after_packet)
        actor_after_flat, _a, _b = _flatten_transition_params(actor_after_packet)
        target_after_flat, _a, _b = _flatten_transition_params(target_after_packet_parts)
        critic_m_live = torch.cat([qf0_m, qf1_m]).contiguous()
        critic_v_live = torch.cat([qf0_v, qf1_v]).contiguous()
        deltas = {
            "transition_weight": (transition_after_flat - transition_flat).abs(),
            "transition_m": (transition_m_after_packet - transition_m).abs(),
            "transition_v": (transition_v_after_packet - transition_v).abs(),
            "entropy_weight": (log_ent_coef_after_packet - log_ent_coef).abs(),
            "entropy_m": (entropy_m_after_packet - entropy_m).abs(),
            "entropy_v": (entropy_v_after_packet - entropy_v).abs(),
            "critic_qf0_weight": (qf0_after_flat - qf0_flat).abs(),
            "critic_qf1_weight": (qf1_after_flat - qf1_flat).abs(),
            "critic_m": (critic_m_after_packet - critic_m_live).abs(),
            "critic_v": (critic_v_after_packet - critic_v_live).abs(),
            "actor_weight": (actor_after_flat - actor_flat).abs(),
            "actor_m": (actor_m_after_packet - actor_m).abs(),
            "actor_v": (actor_v_after_packet - actor_v).abs(),
            "target_weight": (target_after_flat - target_flat).abs(),
            "actor_loss": (actor_loss.reshape(1) - cached_actor_loss).abs(),
        }
        max_by_name = {name: float(delta.max().detach().cpu()) for name, delta in deltas.items()}
        max_delta = max(max_by_name.values())
        step_ok = (
            transition_step == transition_step_after_packet
            and entropy_step == entropy_step_after_packet
            and actor_step == actor_step_after_packet
        )
        records.append({
            "packet": str(packet_path),
            "index": packet_index,
            "passed": bool(max_delta <= args.tolerance and step_ok),
            "max_abs_delta": max_delta,
            "worst_field": max(max_by_name.items(), key=lambda kv: kv[1])[0],
            "step_ok": bool(step_ok),
            "losses": {
                "transition": float(transition_loss.detach().cpu()),
                "critic_qf0": float(qf0_loss.detach().cpu()),
                "critic_qf1": float(qf1_loss.detach().cpu()),
                "actor": float(actor_loss.detach().cpu()),
            },
        })

    stream_ended.record()
    torch.cuda.synchronize(device)
    stream_ms = float(stream_started.elapsed_time(stream_ended))
    passed = all(record["passed"] for record in records)
    report = {
        "format": "walker_explicit_streaming_packet_runner_v1",
        "claim_boundary": (
            "Initializes explicit live adaptive state from the first frozen Walker packet, then streams each "
            "packet update through the same live state without reloading per-packet before-state. This verifies "
            "multi-update explicit state continuity over the exported packet stream. It is not yet the live MuJoCo "
            "learner loop and not a persistent kernel."
        ),
        "packet_glob": args.packet_glob,
        "packets": [str(path) for path in paths],
        "records": records,
        "measured": {
            "stream_ms": stream_ms,
            "stream_us": 1000.0 * stream_ms,
            "packets": len(records),
        },
        "parity": {
            "passed": passed,
            "max_abs_delta": max(record["max_abs_delta"] for record in records),
            "tolerance": float(args.tolerance),
        },
        "next_bridge": "Move this streaming explicit update core into the real GPU Walker learning loop with device-owned replay/sample generation."
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_stream_packets": str(output),
        "passed": passed,
        "packets": len(records),
        "max_abs_delta": report["parity"]["max_abs_delta"],
    }), flush=True)
    return 0 if passed else 1


def command_walker_explicit_adam(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    if not model_zip.exists():
        raise SystemExit(f"missing Walker anchor model: {model_zip}")

    device = torch.device("cuda")
    model = SAC.load(model_zip, device=device)
    weight0 = torch.cat([param.detach().flatten() for param in model.critic.parameters()]).contiguous()
    gen = _generator(args.seed, device)
    grad = torch.randn(weight0.numel(), generator=gen, device=device, dtype=torch.float32) * args.grad_scale
    weight_kernel = weight0.clone()
    weight_ref = weight0.clone()
    m_kernel = torch.zeros_like(weight0)
    v_kernel = torch.zeros_like(weight0)
    m_ref = torch.zeros_like(weight0)
    v_ref = torch.zeros_like(weight0)

    _triton_adam_update(weight_kernel, grad, m_kernel, v_kernel, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=1, block=args.block)
    torch.cuda.synchronize(device)
    weight_kernel.copy_(weight0)
    m_kernel.zero_()
    v_kernel.zero_()
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for step in range(1, args.repeats + 1):
        _triton_adam_update(weight_kernel, grad, m_kernel, v_kernel, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=step, block=args.block)
    end.record()
    torch.cuda.synchronize(device)
    kernel_ms = float(start.elapsed_time(end))

    ref_start = torch.cuda.Event(enable_timing=True)
    ref_end = torch.cuda.Event(enable_timing=True)
    ref_start.record()
    for step in range(1, args.repeats + 1):
        m_ref.mul_(args.beta1).add_(grad, alpha=1.0 - args.beta1)
        v_ref.mul_(args.beta2).addcmul_(grad, grad, value=1.0 - args.beta2)
        m_hat = m_ref / (1.0 - args.beta1 ** step)
        v_hat = v_ref / (1.0 - args.beta2 ** step)
        weight_ref.addcdiv_(m_hat, v_hat.sqrt().add(args.eps), value=-args.learning_rate)
    ref_end.record()
    torch.cuda.synchronize(device)
    torch_ms = float(ref_start.elapsed_time(ref_end))

    deltas = {
        "weight": (weight_ref - weight_kernel).abs(),
        "m": (m_ref - m_kernel).abs(),
        "v": (v_ref - v_kernel).abs(),
    }
    max_delta = max(float(delta.max().detach().cpu()) for delta in deltas.values())
    mean_delta = sum(float(delta.mean().detach().cpu()) for delta in deltas.values()) / len(deltas)
    params = int(weight0.numel())
    report = {
        "format": "walker_explicit_adam_kernel_v1",
        "claim_boundary": (
            "Explicit Triton Adam update over the accepted Walker critic parameter vector with a fixed "
            "device gradient vector. This replaces the optimizer arithmetic when gradients already exist. "
            "It does not replace gradient computation, losses, replay, entropy, or the full learning loop."
        ),
        "source_prefix": str(prefix),
        "gpu": _gpu_properties(),
        "config": {
            "learning_rate": float(args.learning_rate),
            "beta1": float(args.beta1),
            "beta2": float(args.beta2),
            "eps": float(args.eps),
            "grad_scale": float(args.grad_scale),
            "repeats": int(args.repeats),
            "block": int(args.block),
            "seed": int(args.seed),
        },
        "walker_critic_parameter_elements": params,
        "measured": {
            "kernel_ms_total": kernel_ms,
            "kernel_us_per_adam_update": 1000.0 * kernel_ms / args.repeats,
            "kernel_parameter_updates_per_second": (params * args.repeats) / (kernel_ms / 1000.0),
            "torch_ms_total": torch_ms,
            "torch_us_per_adam_update": 1000.0 * torch_ms / args.repeats,
            "torch_parameter_updates_per_second": (params * args.repeats) / (torch_ms / 1000.0),
        },
        "parity": {
            "max_abs_delta": max_delta,
            "mean_abs_delta": mean_delta,
            "passed": bool(max_delta <= args.tolerance),
            "tolerance": float(args.tolerance),
        },
        "checksums": {
            "weight_kernel_sum": float(weight_kernel.sum().detach().cpu()),
            "weight_ref_sum": float(weight_ref.sum().detach().cpu()),
            "m_kernel_sum": float(m_kernel.sum().detach().cpu()),
            "v_kernel_sum": float(v_kernel.sum().detach().cpu()),
        },
        "next_bridge": "Add explicit gradient accumulation for one linear layer, then wire gradient+Adam into one role update.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_explicit_adam": str(output),
        "passed": report["parity"]["passed"],
        "max_abs_delta": max_delta,
        "kernel_us_per_adam_update": report["measured"]["kernel_us_per_adam_update"],
        "params": params,
    }), flush=True)
    return 0 if report["parity"]["passed"] else 1


def command_walker_mujoco_learn(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    import gymnasium as gym
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    transition_pt = prefix.with_suffix(".transition.pt")
    if not model_zip.exists() or not transition_pt.exists():
        raise SystemExit(f"missing Walker anchor artifacts for prefix {prefix}")
    if args.replay_capacity < args.batch_size:
        raise SystemExit("--replay-capacity must be at least --batch-size")

    device = torch.device("cuda")
    model = SAC.load(model_zip, device=device)
    model.actor.train()
    model.critic.train()
    model.critic_target.train()
    env = gym.make(args.env_id)
    obs_np, _ = env.reset(seed=args.seed)
    obs_dim = int(obs_np.shape[0])
    action_dim = int(env.action_space.shape[0])
    transition_model = nn.Sequential(
        nn.Linear(obs_dim + action_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, obs_dim),
    ).to(device)
    transition_state = torch.load(transition_pt, map_location=device)
    transition_model.load_state_dict({key.removeprefix("net."): value for key, value in transition_state.items()})
    transition_model.train()
    transition_optimizer = torch.optim.Adam(transition_model.parameters(), lr=args.learning_rate)

    replay_obs = torch.zeros(args.replay_capacity, obs_dim, device=device, dtype=torch.float32)
    replay_actions = torch.zeros(args.replay_capacity, action_dim, device=device, dtype=torch.float32)
    replay_rewards = torch.zeros(args.replay_capacity, 1, device=device, dtype=torch.float32)
    replay_next_obs = torch.zeros(args.replay_capacity, obs_dim, device=device, dtype=torch.float32)
    replay_dones = torch.zeros(args.replay_capacity, 1, device=device, dtype=torch.float32)
    gen = _generator(args.seed, device)
    write_index = 0
    filled = 0
    updates = 0
    total_return = 0.0
    episode_return = 0.0
    episode_returns: list[float] = []
    learn_gpu_ms = 0.0
    action_gpu_ms = 0.0
    env_step_ms = 0.0
    last_actor_loss = torch.zeros((), device=device)
    last_critic_loss = torch.zeros((), device=device)
    last_transition_loss = torch.zeros((), device=device)
    last_ent_coef_loss = torch.zeros((), device=device)
    last_ent_coef = torch.exp(model.log_ent_coef.detach()) if hasattr(model, "log_ent_coef") else torch.ones((), device=device)

    started = time.perf_counter()
    for step in range(args.steps):
        obs_dev = torch.as_tensor(obs_np, device=device, dtype=torch.float32).view(1, obs_dim)
        action_start = torch.cuda.Event(enable_timing=True)
        action_end = torch.cuda.Event(enable_timing=True)
        action_start.record()
        with torch.no_grad():
            action_dev = model.actor(obs_dev, deterministic=True)
        action_end.record()
        torch.cuda.synchronize(device)
        action_gpu_ms += float(action_start.elapsed_time(action_end))

        env_start = time.perf_counter()
        next_obs_np, reward, terminated, truncated, _ = env.step(action_dev.detach().cpu().numpy()[0])
        env_step_ms += (time.perf_counter() - env_start) * 1000.0
        done = bool(terminated or truncated)
        total_return += float(reward)
        episode_return += float(reward)

        next_obs_dev = torch.as_tensor(next_obs_np, device=device, dtype=torch.float32).view(1, obs_dim)
        replay_obs[write_index:write_index + 1].copy_(obs_dev)
        replay_actions[write_index:write_index + 1].copy_(action_dev)
        replay_rewards[write_index:write_index + 1].fill_(float(reward))
        replay_next_obs[write_index:write_index + 1].copy_(next_obs_dev)
        replay_dones[write_index:write_index + 1].fill_(1.0 if done else 0.0)
        write_index = (write_index + 1) % args.replay_capacity
        filled = min(args.replay_capacity, filled + 1)

        if filled >= args.learning_starts and (step + 1) % args.train_freq == 0:
            for _ in range(args.gradient_steps):
                learn_start = torch.cuda.Event(enable_timing=True)
                learn_end = torch.cuda.Event(enable_timing=True)
                learn_start.record()
                indices = torch.randint(0, filled, (args.batch_size,), generator=gen, device=device)
                batch_obs = replay_obs.index_select(0, indices)
                batch_actions = replay_actions.index_select(0, indices)
                batch_rewards = replay_rewards.index_select(0, indices)
                batch_next_obs = replay_next_obs.index_select(0, indices)
                batch_dones = replay_dones.index_select(0, indices)

                transition_optimizer.zero_grad(set_to_none=True)
                pred_next = transition_model(torch.cat([batch_obs, batch_actions], dim=1))
                last_transition_loss = torch.nn.functional.mse_loss(pred_next, batch_next_obs)
                (args.transition_model_weight * last_transition_loss).backward()
                transition_optimizer.step()

                actions_pi, log_prob = model.actor.action_log_prob(batch_obs)
                log_prob = log_prob.reshape(-1, 1)
                if model.ent_coef_optimizer is not None:
                    last_ent_coef = torch.exp(model.log_ent_coef.detach())
                    last_ent_coef_loss = -(model.log_ent_coef * (log_prob + model.target_entropy).detach()).mean()
                    model.ent_coef_optimizer.zero_grad(set_to_none=True)
                    last_ent_coef_loss.backward()
                    model.ent_coef_optimizer.step()
                else:
                    last_ent_coef = torch.as_tensor(float(model.ent_coef), device=device)

                with torch.no_grad():
                    next_actions, next_log_prob = model.actor.action_log_prob(batch_next_obs)
                    next_log_prob = next_log_prob.reshape(-1, 1)
                    next_q_values = torch.cat(model.critic_target(batch_next_obs, next_actions), dim=1)
                    next_q_values, _ = torch.min(next_q_values, dim=1, keepdim=True)
                    next_q_values = next_q_values - last_ent_coef * next_log_prob
                    target_q = batch_rewards + (1.0 - batch_dones) * args.discount * next_q_values

                current_q_values = model.critic(batch_obs, batch_actions)
                last_critic_loss = 0.5 * sum(torch.nn.functional.mse_loss(current_q, target_q) for current_q in current_q_values)
                model.critic.optimizer.zero_grad(set_to_none=True)
                last_critic_loss.backward()
                model.critic.optimizer.step()

                q_values_pi = torch.cat(model.critic(batch_obs, actions_pi), dim=1)
                min_qf_pi, _ = torch.min(q_values_pi, dim=1, keepdim=True)
                last_actor_loss = (last_ent_coef * log_prob - min_qf_pi).mean()
                model.actor.optimizer.zero_grad(set_to_none=True)
                last_actor_loss.backward()
                model.actor.optimizer.step()

                with torch.no_grad():
                    for live, target in zip(model.critic.parameters(), model.critic_target.parameters()):
                        target.data.mul_(1.0 - args.target_rate).add_(live.data, alpha=args.target_rate)
                learn_end.record()
                torch.cuda.synchronize(device)
                learn_gpu_ms += float(learn_start.elapsed_time(learn_end))
                updates += 1

        if done:
            episode_returns.append(episode_return)
            obs_np, _ = env.reset()
            episode_return = 0.0
        else:
            obs_np = next_obs_np

    torch.cuda.synchronize(device)
    elapsed_wall_ms = (time.perf_counter() - started) * 1000.0
    env.close()
    report = {
        "format": "walker_mujoco_cuda_learning_update_benchmark_v1",
        "claim_boundary": (
            "Runs real MuJoCo Walker2d I/O with accepted SB3 actor/critic weights on CUDA, device-owned "
            "replay tensors, CUDA autograd/Adam updates for transition, entropy, critic, actor, and target "
            "slow-copy. This is a GPU learning-update benchmark, not the final local-PC replacement and not "
            "the exact frozen variational anchor update: actor loss is SAC-style, and the CPU still hosts MuJoCo "
            "and orders update calls."
        ),
        "source_prefix": str(prefix),
        "env_id": args.env_id,
        "gpu": _gpu_properties(),
        "config": {
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "replay_capacity": int(args.replay_capacity),
            "learning_starts": int(args.learning_starts),
            "train_freq": int(args.train_freq),
            "gradient_steps": int(args.gradient_steps),
            "learning_rate": float(args.learning_rate),
            "target_rate": float(args.target_rate),
            "discount": float(args.discount),
            "seed": int(args.seed),
        },
        "measured": {
            "elapsed_wall_ms": elapsed_wall_ms,
            "ms_per_env_step_wall": elapsed_wall_ms / args.steps,
            "action_gpu_ms_total": action_gpu_ms,
            "action_gpu_ms_per_step": action_gpu_ms / args.steps,
            "learn_gpu_ms_total": learn_gpu_ms,
            "learn_gpu_ms_per_update": learn_gpu_ms / max(1, updates),
            "env_step_ms_total": env_step_ms,
            "env_step_ms_per_step": env_step_ms / args.steps,
            "updates": updates,
            "updates_per_second_wall": updates / (elapsed_wall_ms / 1000.0),
        },
        "rollout": {
            "total_return": total_return,
            "completed_episodes": len(episode_returns),
            "episode_returns": episode_returns,
            "partial_episode_return": episode_return,
            "replay_filled": filled,
        },
        "last_losses": {
            "actor_loss": float(last_actor_loss.detach().cpu()),
            "critic_loss": float(last_critic_loss.detach().cpu()),
            "transition_loss": float(last_transition_loss.detach().cpu()),
            "ent_coef_loss": float(last_ent_coef_loss.detach().cpu()),
            "ent_coef": float(last_ent_coef.detach().cpu()),
        },
        "next_bridge": "Replace CUDA autograd with explicit/local update kernels.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_mujoco_learn": str(output),
        "steps": int(args.steps),
        "updates": updates,
        "ms_per_env_step_wall": report["measured"]["ms_per_env_step_wall"],
        "learn_gpu_ms_per_update": report["measured"]["learn_gpu_ms_per_update"],
        "total_return": total_return,
        "completed_episodes": len(episode_returns),
    }), flush=True)
    return 0


def _actor_sample_from_parts(observations: torch.Tensor, actor_parts: list[torch.Tensor], gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _z0, _h0, _z2, _h2, mean, _raw_log_std, log_std = _actor_forward_from_parts(observations, actor_parts)
    noise = torch.randn(mean.shape, generator=gen, device=mean.device, dtype=mean.dtype)
    raw_action = mean + torch.exp(log_std) * noise
    action = torch.tanh(raw_action)
    log_prob = _tanh_gaussian_log_prob_from_parts(raw_action, action, mean, log_std)
    return raw_action, action, log_prob


def command_walker_mujoco_explicit_learn(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if triton is None:
        raise SystemExit("Triton unavailable")
    import gymnasium as gym
    from stable_baselines3 import SAC

    prefix = Path(args.walker_anchor_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    model_zip = prefix.with_suffix(".zip")
    transition_pt = prefix.with_suffix(".transition.pt")
    if not model_zip.exists() or not transition_pt.exists():
        raise SystemExit(f"missing Walker anchor artifacts for prefix {prefix}")
    if args.replay_capacity < args.batch_size:
        raise SystemExit("--replay-capacity must be at least --batch-size")

    device = torch.device("cuda")
    model = SAC.load(model_zip, device=device)
    actor_state = model.actor.state_dict()
    critic_state = model.critic.state_dict()
    critic_target_state = model.critic_target.state_dict()
    transition_state = torch.load(transition_pt, map_location=device)

    actor_parts = [
        _state_tensor(actor_state, "latent_pi.0.weight", device),
        _state_tensor(actor_state, "latent_pi.0.bias", device),
        _state_tensor(actor_state, "latent_pi.2.weight", device),
        _state_tensor(actor_state, "latent_pi.2.bias", device),
        _state_tensor(actor_state, "mu.weight", device),
        _state_tensor(actor_state, "mu.bias", device),
        _state_tensor(actor_state, "log_std.weight", device),
        _state_tensor(actor_state, "log_std.bias", device),
    ]
    qf0_parts = [
        _state_tensor(critic_state, "qf0.0.weight", device),
        _state_tensor(critic_state, "qf0.0.bias", device),
        _state_tensor(critic_state, "qf0.2.weight", device),
        _state_tensor(critic_state, "qf0.2.bias", device),
        _state_tensor(critic_state, "qf0.4.weight", device),
        _state_tensor(critic_state, "qf0.4.bias", device),
    ]
    qf1_parts = [
        _state_tensor(critic_state, "qf1.0.weight", device),
        _state_tensor(critic_state, "qf1.0.bias", device),
        _state_tensor(critic_state, "qf1.2.weight", device),
        _state_tensor(critic_state, "qf1.2.bias", device),
        _state_tensor(critic_state, "qf1.4.weight", device),
        _state_tensor(critic_state, "qf1.4.bias", device),
    ]
    target_parts = []
    for head in ("qf0", "qf1"):
        for layer in ("0", "2", "4"):
            target_parts.append(_state_tensor(critic_target_state, f"{head}.{layer}.weight", device))
            target_parts.append(_state_tensor(critic_target_state, f"{head}.{layer}.bias", device))
    transition_parts = [
        _state_tensor(transition_state, "net.0.weight", device),
        _state_tensor(transition_state, "net.0.bias", device),
        _state_tensor(transition_state, "net.2.weight", device),
        _state_tensor(transition_state, "net.2.bias", device),
        _state_tensor(transition_state, "net.4.weight", device),
        _state_tensor(transition_state, "net.4.bias", device),
    ]

    actor_flat, actor_shapes, actor_sizes = _flatten_transition_params(actor_parts)
    qf0_flat, qf0_shapes, qf0_sizes = _flatten_transition_params(qf0_parts)
    qf1_flat, qf1_shapes, qf1_sizes = _flatten_transition_params(qf1_parts)
    transition_flat, transition_shapes, transition_sizes = _flatten_transition_params(transition_parts)
    target_flat, target_shapes, target_sizes = _flatten_transition_params(target_parts)
    actor_m = torch.zeros_like(actor_flat)
    actor_v = torch.zeros_like(actor_flat)
    qf0_m = torch.zeros_like(qf0_flat)
    qf0_v = torch.zeros_like(qf0_flat)
    qf1_m = torch.zeros_like(qf1_flat)
    qf1_v = torch.zeros_like(qf1_flat)
    transition_m = torch.zeros_like(transition_flat)
    transition_v = torch.zeros_like(transition_flat)
    actor_step = qf0_step = qf1_step = transition_step = 0
    log_ent_coef = torch.zeros(1, device=device, dtype=torch.float32)
    entropy_m = torch.zeros_like(log_ent_coef)
    entropy_v = torch.zeros_like(log_ent_coef)
    entropy_step = 0

    env = gym.make(args.env_id)
    obs_np, _ = env.reset(seed=args.seed)
    obs_dim = int(obs_np.shape[0])
    action_dim = int(env.action_space.shape[0])
    replay_obs = torch.zeros(args.replay_capacity, obs_dim, device=device, dtype=torch.float32)
    replay_actions = torch.zeros(args.replay_capacity, action_dim, device=device, dtype=torch.float32)
    replay_rewards = torch.zeros(args.replay_capacity, 1, device=device, dtype=torch.float32)
    replay_next_obs = torch.zeros(args.replay_capacity, obs_dim, device=device, dtype=torch.float32)
    replay_dones = torch.zeros(args.replay_capacity, 1, device=device, dtype=torch.float32)
    gen = _generator(args.seed, device)
    write_index = 0
    filled = 0
    updates = 0
    total_return = 0.0
    episode_return = 0.0
    episode_returns: list[float] = []
    action_gpu_ms = 0.0
    learn_gpu_ms = 0.0
    env_step_ms = 0.0
    last_transition_loss = torch.zeros((), device=device)
    last_critic_loss = torch.zeros((), device=device)
    last_actor_loss = torch.zeros((), device=device)
    last_entropy_grad = torch.zeros((), device=device)

    started = time.perf_counter()
    for step in range(args.steps):
        obs_dev = torch.as_tensor(obs_np, device=device, dtype=torch.float32).view(1, obs_dim)
        action_start = torch.cuda.Event(enable_timing=True)
        action_end = torch.cuda.Event(enable_timing=True)
        action_start.record()
        with torch.no_grad():
            _z0, _h0, _z2, _h2, mean, _raw_log_std, _log_std = _actor_forward_from_parts(obs_dev, actor_parts)
            action_dev = torch.tanh(mean)
        action_end.record()
        torch.cuda.synchronize(device)
        action_gpu_ms += float(action_start.elapsed_time(action_end))

        env_start = time.perf_counter()
        next_obs_np, reward, terminated, truncated, _ = env.step(action_dev.detach().cpu().numpy()[0])
        env_step_ms += (time.perf_counter() - env_start) * 1000.0
        done = bool(terminated or truncated)
        total_return += float(reward)
        episode_return += float(reward)

        next_obs_dev = torch.as_tensor(next_obs_np, device=device, dtype=torch.float32).view(1, obs_dim)
        replay_obs[write_index:write_index + 1].copy_(obs_dev)
        replay_actions[write_index:write_index + 1].copy_(action_dev)
        replay_rewards[write_index:write_index + 1].fill_(float(reward))
        replay_next_obs[write_index:write_index + 1].copy_(next_obs_dev)
        replay_dones[write_index:write_index + 1].fill_(1.0 if done else 0.0)
        write_index = (write_index + 1) % args.replay_capacity
        filled = min(args.replay_capacity, filled + 1)

        if filled >= args.learning_starts and (step + 1) % args.train_freq == 0:
            for _ in range(args.gradient_steps):
                learn_start = torch.cuda.Event(enable_timing=True)
                learn_end = torch.cuda.Event(enable_timing=True)
                learn_start.record()
                indices = torch.randint(0, filled, (args.batch_size,), generator=gen, device=device)
                batch_obs = replay_obs.index_select(0, indices)
                batch_actions = replay_actions.index_select(0, indices)
                batch_rewards = replay_rewards.index_select(0, indices)
                batch_next_obs = replay_next_obs.index_select(0, indices)
                batch_dones = replay_dones.index_select(0, indices)
                obs_actions = torch.cat([batch_obs, batch_actions], dim=1)

                transition_grads, _pred_next, last_transition_loss = _explicit_mlp3_mse_grads(
                    obs_actions, batch_next_obs, transition_parts,
                    block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
                )
                transition_grad_flat, _ts, _tz = _flatten_transition_params(transition_grads)
                transition_grad_flat = transition_grad_flat * float(args.transition_model_weight)
                _triton_adam_update(transition_flat, transition_grad_flat, transition_m, transition_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=transition_step + 1, block=args.block)
                transition_step += 1
                transition_parts = _split_flat(transition_flat, transition_shapes, transition_sizes)

                raw_pi, _actions_pi_entropy, entropy_log_prob = _actor_sample_from_parts(batch_obs, actor_parts, gen)
                entropy_log_prob = entropy_log_prob.reshape(-1, 1)
                ent_coef_before = float(torch.exp(log_ent_coef.detach()).cpu()[0])
                entropy_grad = -(entropy_log_prob + float(model.target_entropy)).mean().reshape(1)
                last_entropy_grad = entropy_grad.reshape(())
                _triton_adam_update(log_ent_coef, entropy_grad, entropy_m, entropy_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=entropy_step + 1, block=args.block)
                entropy_step += 1

                with torch.no_grad():
                    _next_raw, next_actions, next_log_prob = _actor_sample_from_parts(batch_next_obs, actor_parts, gen)
                    target_input = torch.cat([batch_next_obs, next_actions], dim=1)
                    _z0t0, _h0t0, _z2t0, _h2t0, target_q0 = _mlp3_forward_from_parts(target_input, target_parts[:6])
                    _z0t1, _h0t1, _z2t1, _h2t1, target_q1 = _mlp3_forward_from_parts(target_input, target_parts[6:])
                    target_next_q = torch.minimum(target_q0, target_q1) - ent_coef_before * next_log_prob.reshape(-1, 1)
                    target_q = batch_rewards + (1.0 - batch_dones) * args.discount * target_next_q

                qf0_grads, _q0_before, qf0_loss = _explicit_mlp3_mse_grads(
                    obs_actions, target_q, qf0_parts,
                    block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
                )
                qf0_grad_flat, _q0s, _q0z = _flatten_transition_params(qf0_grads)
                qf0_grad_flat = qf0_grad_flat * 0.5
                _triton_adam_update(qf0_flat, qf0_grad_flat, qf0_m, qf0_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=qf0_step + 1, block=args.block)
                qf0_step += 1
                qf0_parts = _split_flat(qf0_flat, qf0_shapes, qf0_sizes)

                qf1_grads, _q1_before, qf1_loss = _explicit_mlp3_mse_grads(
                    obs_actions, target_q, qf1_parts,
                    block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
                )
                qf1_grad_flat, _q1s, _q1z = _flatten_transition_params(qf1_grads)
                qf1_grad_flat = qf1_grad_flat * 0.5
                _triton_adam_update(qf1_flat, qf1_grad_flat, qf1_m, qf1_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=qf1_step + 1, block=args.block)
                qf1_step += 1
                qf1_parts = _split_flat(qf1_flat, qf1_shapes, qf1_sizes)
                last_critic_loss = 0.5 * (qf0_loss + qf1_loss)

                repeated = batch_obs.repeat_interleave(args.policy_samples, dim=0)
                _z0a, _h0a, _z2a, _h2a, mean_a, _raw_log_std_a, log_std_a = _actor_forward_from_parts(repeated, actor_parts)
                noise = torch.randn(mean_a.shape, generator=gen, device=device, dtype=mean_a.dtype)
                raw_actions = mean_a + torch.exp(log_std_a) * noise
                actor_grads, last_actor_loss, _actor_log_prob = _explicit_actor_variational_grads(
                    batch_obs, raw_actions, actor_parts, qf0_parts, qf1_parts,
                    ent_coef=ent_coef_before, policy_samples=args.policy_samples,
                    block_o=args.block_o, block_i=args.block_i, block_b=args.block_b,
                )
                actor_grad_flat, _as, _az = _flatten_transition_params(actor_grads)
                _triton_adam_update(actor_flat, actor_grad_flat, actor_m, actor_v, lr=args.learning_rate, beta1=args.beta1, beta2=args.beta2, eps=args.eps, step=actor_step + 1, block=args.block)
                actor_step += 1
                actor_parts = _split_flat(actor_flat, actor_shapes, actor_sizes)

                live_critic_flat = torch.cat([qf0_flat, qf1_flat]).contiguous()
                _triton_slowcopy(live_critic_flat, target_flat, args.target_rate, block=args.block)
                target_parts = _split_flat(target_flat, target_shapes, target_sizes)

                learn_end.record()
                torch.cuda.synchronize(device)
                learn_gpu_ms += float(learn_start.elapsed_time(learn_end))
                updates += 1

        if done:
            episode_returns.append(episode_return)
            obs_np, _ = env.reset()
            episode_return = 0.0
        else:
            obs_np = next_obs_np

    torch.cuda.synchronize(device)
    elapsed_wall_ms = (time.perf_counter() - started) * 1000.0
    env.close()
    report = {
        "format": "walker_mujoco_explicit_update_smoke_v1",
        "claim_boundary": (
            "Runs real MuJoCo Walker2d I/O with live GPU tensors for actor, G/critic, transition, target, "
            "entropy, and optimizer state. Learning updates use explicit gradient transport and explicit Adam/target "
            "kernels rather than PyTorch autograd or optimizer.step. This is a short integration smoke test, not a "
            "300k neutral-to-gait acquisition result and not a persistent kernel."
        ),
        "source_prefix": str(prefix),
        "env_id": args.env_id,
        "gpu": _gpu_properties(),
        "config": {
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "replay_capacity": int(args.replay_capacity),
            "learning_starts": int(args.learning_starts),
            "train_freq": int(args.train_freq),
            "gradient_steps": int(args.gradient_steps),
            "policy_samples": int(args.policy_samples),
            "learning_rate": float(args.learning_rate),
            "target_rate": float(args.target_rate),
            "discount": float(args.discount),
            "transition_model_weight": float(args.transition_model_weight),
            "seed": int(args.seed),
        },
        "measured": {
            "elapsed_wall_ms": elapsed_wall_ms,
            "ms_per_env_step_wall": elapsed_wall_ms / args.steps,
            "action_gpu_ms_total": action_gpu_ms,
            "action_gpu_ms_per_step": action_gpu_ms / args.steps,
            "learn_gpu_ms_total": learn_gpu_ms,
            "learn_gpu_ms_per_update": learn_gpu_ms / max(1, updates),
            "env_step_ms_total": env_step_ms,
            "env_step_ms_per_step": env_step_ms / args.steps,
            "updates": updates,
        },
        "rollout": {
            "total_return": total_return,
            "completed_episodes": len(episode_returns),
            "episode_returns": episode_returns,
            "partial_episode_return": episode_return,
            "replay_filled": filled,
        },
        "last_losses": {
            "actor_loss": float(last_actor_loss.detach().cpu()),
            "critic_loss": float(last_critic_loss.detach().cpu()),
            "transition_loss": float(last_transition_loss.detach().cpu()),
            "entropy_grad": float(last_entropy_grad.detach().cpu()),
            "ent_coef": float(torch.exp(log_ent_coef.detach()).cpu()[0]),
        },
        "next_bridge": "Compare this explicit live-update loop against the CUDA-autograd loop over longer runs, then move replay/sample generation fully into a persistent device loop.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps({
        "walker_mujoco_explicit_learn": str(output),
        "steps": int(args.steps),
        "updates": updates,
        "ms_per_env_step_wall": report["measured"]["ms_per_env_step_wall"],
        "learn_gpu_ms_per_update": report["measured"]["learn_gpu_ms_per_update"],
        "total_return": total_return,
        "completed_episodes": len(episode_returns),
    }), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    packet = subparsers.add_parser("packet-parity", help="run the first GPU-resident packet parity milestone")
    packet.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    packet.add_argument("--seed", type=int, default=7)
    packet.add_argument("--replay-capacity", type=int, default=1024)
    packet.add_argument("--batch-size", type=int, default=64)
    packet.add_argument("--fanin", type=int, default=128)
    packet.add_argument("--learning-rate", type=float, default=3.0e-4)
    packet.add_argument("--entropy-learning-rate", type=float, default=3.0e-4)
    packet.add_argument("--target-rate", type=float, default=0.005)
    packet.add_argument("--tolerance", type=float, default=5.0e-6)
    packet.add_argument("--output", default=str(DEFAULT_OUTPUT))
    packet.set_defaults(func=command_packet_parity)

    resident = subparsers.add_parser("resident-neurons", help="benchmark GPU-resident local neuron update lanes")
    resident.add_argument("--neurons", default="1024,4096,16384,65536,262144")
    resident.add_argument("--fanin", default="8,16,32")
    resident.add_argument("--ticks", type=int, default=256)
    resident.add_argument("--block", type=int, default=128)
    resident.add_argument("--repeats", type=int, default=5)
    resident.add_argument("--seed", type=int, default=7)
    resident.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "resident_neurons.json"))
    resident.set_defaults(func=command_resident_neurons)


    estimate = subparsers.add_parser("engine-estimate", help="estimate Moravec-style tick latency for GPU-local and hypothetical ASIC-local engines")
    estimate.add_argument("--benchmark-json", default=str(ROOT / "runs" / "gpu_resident" / "resident_neurons_dense_fanin_sweep.json"))
    estimate.add_argument("--neurons", type=int, default=16384)
    estimate.add_argument("--fanin", type=int, default=128)
    estimate.add_argument("--pc-rounds", type=int, default=8)
    estimate.add_argument("--batch-size", type=int, default=64)
    estimate.add_argument("--learning-updates-per-tick", type=float, default=1.0)
    estimate.add_argument("--control-hz", type=float, default=1000.0)
    estimate.add_argument("--asic-clock-mhz", type=float, default=500.0)
    estimate.add_argument("--asic-physical-tiles", type=int, default=0, help="0 means one physical tile per logical neuron")
    estimate.add_argument("--asic-forward-cycles-per-synapse", type=int, default=1)
    estimate.add_argument("--asic-learn-cycles-per-synapse", type=int, default=4)
    estimate.add_argument("--asic-tick-overhead-cycles", type=int, default=16)
    estimate.add_argument("--local-accesses-per-forward-synapse", type=float, default=2.0)
    estimate.add_argument("--local-accesses-per-learning-synapse", type=float, default=9.0)
    estimate.add_argument("--local-access-bytes", type=float, default=2.0)
    estimate.add_argument("--local-access-energy-pj", type=float, default=0.2)
    estimate.add_argument("--mac-energy-pj", type=float, default=0.05)
    estimate.add_argument("--gpu-bytes-per-forward-synapse", type=float, default=8.0)
    estimate.add_argument("--gpu-bytes-per-learning-synapse", type=float, default=36.0)
    estimate.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "engine_estimate.json"))
    estimate.set_defaults(func=command_engine_estimate)


    inner = subparsers.add_parser("gpu-inner-loop", help="run a single-launch GPU-owned multi-tick learner loop chunk")
    inner.add_argument("--neurons", type=int, default=16384)
    inner.add_argument("--fanin", type=int, default=128)
    inner.add_argument("--ticks", type=int, default=1024)
    inner.add_argument("--block", type=int, default=128)
    inner.add_argument("--repeats", type=int, default=3)
    inner.add_argument("--seed", type=int, default=7)
    inner.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "gpu_inner_loop.json"))
    inner.set_defaults(func=command_gpu_inner_loop)


    walker = subparsers.add_parser("walker-topology-gpu", help="benchmark GPU-local execution for the accepted Walker anchor layer topology")
    walker.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    walker.add_argument("--sample-parallelism", type=int, default=64)
    walker.add_argument("--ticks", type=int, default=128)
    walker.add_argument("--block", type=int, default=128)
    walker.add_argument("--repeats", type=int, default=3)
    walker.add_argument("--seed", type=int, default=7)
    walker.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_topology_gpu.json"))
    walker.set_defaults(func=command_walker_topology_gpu)


    forward = subparsers.add_parser("walker-forward-gpu", help="run actual Walker anchor tensors through Triton forward kernels and compare PyTorch")
    forward.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    forward.add_argument("--batch-size", type=int, default=64)
    forward.add_argument("--seed", type=int, default=7)
    forward.add_argument("--tolerance", type=float, default=2.0e-4)
    forward.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_forward_gpu.json"))
    forward.set_defaults(func=command_walker_forward_gpu)

    update = subparsers.add_parser("walker-update-gpu", help="run a real exported Walker forced packet through GPU forward/objective bridge")
    update.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_seed7_update000000.npz"))
    update.add_argument("--tolerance", type=float, default=1.0e-3)
    update.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_update_gpu_packet000000.json"))
    update.set_defaults(func=command_walker_update_gpu)

    device_loop = subparsers.add_parser("walker-device-loop", help="benchmark Walker-shaped policy/replay/G/transition phases with device-owned state")
    device_loop.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    device_loop.add_argument("--ticks", type=int, default=128)
    device_loop.add_argument("--warmup-ticks", type=int, default=8)
    device_loop.add_argument("--batch-size", type=int, default=64)
    device_loop.add_argument("--replay-capacity", type=int, default=8192)
    device_loop.add_argument("--seed", type=int, default=7)
    device_loop.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_device_loop.json"))
    device_loop.set_defaults(func=command_walker_device_loop)

    graph = subparsers.add_parser("walker-cuda-graph", help="benchmark a captured Walker-shaped phase packet as a CUDA Graph")
    graph.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    graph.add_argument("--replays", type=int, default=2048)
    graph.add_argument("--warmup-replays", type=int, default=8)
    graph.add_argument("--batch-size", type=int, default=64)
    graph.add_argument("--replay-capacity", type=int, default=8192)
    graph.add_argument("--seed", type=int, default=7)
    graph.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_cuda_graph.json"))
    graph.set_defaults(func=command_walker_cuda_graph)

    mujoco = subparsers.add_parser("walker-mujoco-io", help="run real MuJoCo Walker I/O with GPU policy and device-owned replay/G/transition phases")
    mujoco.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    mujoco.add_argument("--env-id", default="Walker2d-v5")
    mujoco.add_argument("--steps", type=int, default=512)
    mujoco.add_argument("--batch-size", type=int, default=64)
    mujoco.add_argument("--replay-capacity", type=int, default=8192)
    mujoco.add_argument("--seed", type=int, default=7)
    mujoco.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_mujoco_io.json"))
    mujoco.set_defaults(func=command_walker_mujoco_io)

    learn = subparsers.add_parser("walker-mujoco-learn", help="run real MuJoCo Walker I/O with CUDA autograd/Adam learning updates")
    learn.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    learn.add_argument("--env-id", default="Walker2d-v5")
    learn.add_argument("--steps", type=int, default=512)
    learn.add_argument("--batch-size", type=int, default=64)
    learn.add_argument("--replay-capacity", type=int, default=8192)
    learn.add_argument("--learning-starts", type=int, default=64)
    learn.add_argument("--train-freq", type=int, default=1)
    learn.add_argument("--gradient-steps", type=int, default=1)
    learn.add_argument("--learning-rate", type=float, default=3.0e-4)
    learn.add_argument("--target-rate", type=float, default=0.005)
    learn.add_argument("--discount", type=float, default=0.99)
    learn.add_argument("--transition-model-weight", type=float, default=1.0)
    learn.add_argument("--seed", type=int, default=7)
    learn.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_mujoco_learn.json"))
    learn.set_defaults(func=command_walker_mujoco_learn)

    explicit_learn = subparsers.add_parser("walker-mujoco-explicit-learn", help="run real MuJoCo Walker I/O with explicit GPU update kernels")
    explicit_learn.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    explicit_learn.add_argument("--env-id", default="Walker2d-v5")
    explicit_learn.add_argument("--steps", type=int, default=512)
    explicit_learn.add_argument("--batch-size", type=int, default=64)
    explicit_learn.add_argument("--replay-capacity", type=int, default=8192)
    explicit_learn.add_argument("--learning-starts", type=int, default=64)
    explicit_learn.add_argument("--train-freq", type=int, default=1)
    explicit_learn.add_argument("--gradient-steps", type=int, default=1)
    explicit_learn.add_argument("--policy-samples", type=int, default=64)
    explicit_learn.add_argument("--learning-rate", type=float, default=3.0e-4)
    explicit_learn.add_argument("--beta1", type=float, default=0.9)
    explicit_learn.add_argument("--beta2", type=float, default=0.999)
    explicit_learn.add_argument("--eps", type=float, default=1.0e-8)
    explicit_learn.add_argument("--target-rate", type=float, default=0.005)
    explicit_learn.add_argument("--discount", type=float, default=0.99)
    explicit_learn.add_argument("--transition-model-weight", type=float, default=1.0)
    explicit_learn.add_argument("--block", type=int, default=256)
    explicit_learn.add_argument("--block-o", type=int, default=16)
    explicit_learn.add_argument("--block-i", type=int, default=16)
    explicit_learn.add_argument("--block-b", type=int, default=32)
    explicit_learn.add_argument("--seed", type=int, default=7)
    explicit_learn.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_mujoco_explicit_learn.json"))
    explicit_learn.set_defaults(func=command_walker_mujoco_explicit_learn)

    slowcopy = subparsers.add_parser("walker-explicit-slowcopy", help="run explicit Triton target slow-copy kernel on Walker critic target weights")
    slowcopy.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    slowcopy.add_argument("--target-rate", type=float, default=0.005)
    slowcopy.add_argument("--repeats", type=int, default=1000)
    slowcopy.add_argument("--block", type=int, default=256)
    slowcopy.add_argument("--tolerance", type=float, default=1.0e-5)
    slowcopy.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_slowcopy.json"))
    slowcopy.set_defaults(func=command_walker_explicit_slowcopy)

    adam = subparsers.add_parser("walker-explicit-adam", help="run explicit Triton Adam kernel on Walker critic weights with fixed gradients")
    adam.add_argument("--walker-anchor-prefix", default=str(ROOT / "runs" / "millidge_m3" / "transition_precision_epistemic_seed7_batch64_warmup5000_300k"))
    adam.add_argument("--learning-rate", type=float, default=3.0e-4)
    adam.add_argument("--beta1", type=float, default=0.9)
    adam.add_argument("--beta2", type=float, default=0.999)
    adam.add_argument("--eps", type=float, default=1.0e-8)
    adam.add_argument("--grad-scale", type=float, default=0.01)
    adam.add_argument("--repeats", type=int, default=100)
    adam.add_argument("--block", type=int, default=256)
    adam.add_argument("--seed", type=int, default=7)
    adam.add_argument("--tolerance", type=float, default=1.0e-4)
    adam.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_adam.json"))
    adam.set_defaults(func=command_walker_explicit_adam)

    grad = subparsers.add_parser("walker-explicit-linear-grad", help="run explicit Triton batch64 gradient accumulation for one Walker transition linear layer")
    grad.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_seed7_update000000.npz"))
    grad.add_argument("--layer", choices=("net4", "net2", "net0"), default="net4")
    grad.add_argument("--repeats", type=int, default=1000)
    grad.add_argument("--block-o", type=int, default=16)
    grad.add_argument("--block-i", type=int, default=16)
    grad.add_argument("--block-b", type=int, default=32)
    grad.add_argument("--tolerance", type=float, default=1.0e-6)
    grad.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_linear_grad.json"))
    grad.set_defaults(func=command_walker_explicit_linear_grad)

    transition_update = subparsers.add_parser("walker-explicit-transition-update", help="run one full explicit transition-model gradient+Adam update on a Walker packet")
    transition_update.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_seed7_update000000.npz"))
    transition_update.add_argument("--learning-rate", type=float, default=3.0e-4)
    transition_update.add_argument("--beta1", type=float, default=0.9)
    transition_update.add_argument("--beta2", type=float, default=0.999)
    transition_update.add_argument("--eps", type=float, default=1.0e-8)
    transition_update.add_argument("--block", type=int, default=256)
    transition_update.add_argument("--block-o", type=int, default=16)
    transition_update.add_argument("--block-i", type=int, default=16)
    transition_update.add_argument("--block-b", type=int, default=32)
    transition_update.add_argument("--tolerance", type=float, default=1.0e-5)
    transition_update.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_transition_update.json"))
    transition_update.set_defaults(func=command_walker_explicit_transition_update)

    critic_update = subparsers.add_parser("walker-explicit-critic-update", help="run one explicit G/critic-head gradient+Adam update on a Walker packet")
    critic_update.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_seed7_update000000.npz"))
    critic_update.add_argument("--head", choices=("qf0", "qf1"), default="qf0")
    critic_update.add_argument("--learning-rate", type=float, default=3.0e-4)
    critic_update.add_argument("--beta1", type=float, default=0.9)
    critic_update.add_argument("--beta2", type=float, default=0.999)
    critic_update.add_argument("--eps", type=float, default=1.0e-8)
    critic_update.add_argument("--discount", type=float, default=0.99)
    critic_update.add_argument("--loss-scale", type=float, default=1.0)
    critic_update.add_argument("--policy-output-tanh", action="store_true")
    critic_update.add_argument("--cached-target-actions", action="store_true")
    critic_update.add_argument("--cached-target-q", action="store_true")
    critic_update.add_argument("--twin-min-target", action="store_true")
    critic_update.add_argument("--entropy-target", action="store_true")
    critic_update.add_argument("--entropy-source", choices=("cached", "logstd-proxy"), default="cached")
    critic_update.add_argument("--transition-coupling-target", action="store_true")
    critic_update.add_argument("--transition-coupling", type=float, default=0.05)
    critic_update.add_argument("--block", type=int, default=256)
    critic_update.add_argument("--block-o", type=int, default=16)
    critic_update.add_argument("--block-i", type=int, default=16)
    critic_update.add_argument("--block-b", type=int, default=32)
    critic_update.add_argument("--tolerance", type=float, default=1.0e-5)
    critic_update.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_critic_update.json"))
    critic_update.set_defaults(func=command_walker_explicit_critic_update)

    entropy_update = subparsers.add_parser("walker-explicit-entropy-update", help="run one explicit automatic entropy/temperature Adam update on a Walker packet")
    entropy_update.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_seed7_update000000.npz"))
    entropy_update.add_argument("--learning-rate", type=float, default=3.0e-4)
    entropy_update.add_argument("--beta1", type=float, default=0.9)
    entropy_update.add_argument("--beta2", type=float, default=0.999)
    entropy_update.add_argument("--eps", type=float, default=1.0e-8)
    entropy_update.add_argument("--target-entropy", type=float, default=-6.0)
    entropy_update.add_argument("--block", type=int, default=256)
    entropy_update.add_argument("--tolerance", type=float, default=1.0e-7)
    entropy_update.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_entropy_update.json"))
    entropy_update.set_defaults(func=command_walker_explicit_entropy_update)

    packet_target = subparsers.add_parser("walker-explicit-packet-target-update", help="run exact packet target-network slow-copy parity")
    packet_target.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_seed7_update000000.npz"))
    packet_target.add_argument("--target-rate", type=float, default=0.005)
    packet_target.add_argument("--block", type=int, default=256)
    packet_target.add_argument("--tolerance", type=float, default=1.0e-6)
    packet_target.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_packet_target_update.json"))
    packet_target.set_defaults(func=command_walker_explicit_packet_target_update)

    actor_update = subparsers.add_parser("walker-explicit-actor-update", help="run one explicit variational actor gradient+Adam update on a Walker packet")
    actor_update.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_cached_seed7_update000000.npz"))
    actor_update.add_argument("--learning-rate", type=float, default=3.0e-4)
    actor_update.add_argument("--beta1", type=float, default=0.9)
    actor_update.add_argument("--beta2", type=float, default=0.999)
    actor_update.add_argument("--eps", type=float, default=1.0e-8)
    actor_update.add_argument("--policy-samples", type=int, default=64)
    actor_update.add_argument("--block", type=int, default=256)
    actor_update.add_argument("--block-o", type=int, default=16)
    actor_update.add_argument("--block-i", type=int, default=16)
    actor_update.add_argument("--block-b", type=int, default=32)
    actor_update.add_argument("--tolerance", type=float, default=1.0e-5)
    actor_update.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_actor_update.json"))
    actor_update.set_defaults(func=command_walker_explicit_actor_update)

    packet_suite = subparsers.add_parser("walker-explicit-packet-suite", help="run explicit packet update primitives in frozen Walker update order")
    packet_suite.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_cached_seed7_update000000.npz"))
    packet_suite.add_argument("--learning-rate", type=float, default=3.0e-4)
    packet_suite.add_argument("--beta1", type=float, default=0.9)
    packet_suite.add_argument("--beta2", type=float, default=0.999)
    packet_suite.add_argument("--eps", type=float, default=1.0e-8)
    packet_suite.add_argument("--discount", type=float, default=0.99)
    packet_suite.add_argument("--target-rate", type=float, default=0.005)
    packet_suite.add_argument("--target-entropy", type=float, default=-6.0)
    packet_suite.add_argument("--policy-samples", type=int, default=64)
    packet_suite.add_argument("--block", type=int, default=256)
    packet_suite.add_argument("--block-o", type=int, default=16)
    packet_suite.add_argument("--block-i", type=int, default=16)
    packet_suite.add_argument("--block-b", type=int, default=32)
    packet_suite.add_argument("--tolerance", type=float, default=1.0e-5)
    packet_suite.add_argument("--output-dir", default=str(ROOT / "runs" / "gpu_resident" / "packet_suite_parts"))
    packet_suite.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_packet_suite.json"))
    packet_suite.set_defaults(func=command_walker_explicit_packet_suite)

    fused_packet = subparsers.add_parser("walker-explicit-fused-packet", help="run one fused stateful explicit Walker packet update")
    fused_packet.add_argument("--packet", default=str(ROOT / "runs" / "forced_packets" / "stream_cached_seed7_update000000.npz"))
    fused_packet.add_argument("--learning-rate", type=float, default=3.0e-4)
    fused_packet.add_argument("--beta1", type=float, default=0.9)
    fused_packet.add_argument("--beta2", type=float, default=0.999)
    fused_packet.add_argument("--eps", type=float, default=1.0e-8)
    fused_packet.add_argument("--target-rate", type=float, default=0.005)
    fused_packet.add_argument("--target-entropy", type=float, default=-6.0)
    fused_packet.add_argument("--policy-samples", type=int, default=64)
    fused_packet.add_argument("--block", type=int, default=256)
    fused_packet.add_argument("--block-o", type=int, default=16)
    fused_packet.add_argument("--block-i", type=int, default=16)
    fused_packet.add_argument("--block-b", type=int, default=32)
    fused_packet.add_argument("--tolerance", type=float, default=1.0e-5)
    fused_packet.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_fused_packet.json"))
    fused_packet.set_defaults(func=command_walker_explicit_fused_packet)

    continuity = subparsers.add_parser("walker-packet-continuity", help="audit adaptive after-state to next before-state continuity for forced Walker packets")
    continuity.add_argument("--packet-glob", default="runs/forced_packets/stream_cached_seed7_update*.npz")
    continuity.add_argument("--tolerance", type=float, default=0.0)
    continuity.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_packet_continuity.json"))
    continuity.set_defaults(func=command_walker_packet_continuity)

    stream_packets = subparsers.add_parser("walker-explicit-stream-packets", help="stream fused explicit updates over forced Walker packets without reloading before-state")
    stream_packets.add_argument("--packet-glob", default="runs/forced_packets/stream_cached_seed7_update*.npz")
    stream_packets.add_argument("--learning-rate", type=float, default=3.0e-4)
    stream_packets.add_argument("--beta1", type=float, default=0.9)
    stream_packets.add_argument("--beta2", type=float, default=0.999)
    stream_packets.add_argument("--eps", type=float, default=1.0e-8)
    stream_packets.add_argument("--target-rate", type=float, default=0.005)
    stream_packets.add_argument("--target-entropy", type=float, default=-6.0)
    stream_packets.add_argument("--policy-samples", type=int, default=64)
    stream_packets.add_argument("--block", type=int, default=256)
    stream_packets.add_argument("--block-o", type=int, default=16)
    stream_packets.add_argument("--block-i", type=int, default=16)
    stream_packets.add_argument("--block-b", type=int, default=32)
    stream_packets.add_argument("--tolerance", type=float, default=1.0e-5)
    stream_packets.add_argument("--output", default=str(ROOT / "runs" / "gpu_resident" / "walker_explicit_stream_packets.json"))
    stream_packets.set_defaults(func=command_walker_explicit_stream_packets)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
