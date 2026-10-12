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

import torch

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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
