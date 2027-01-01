"""Deterministic policy for the dimensions that KAI can choose before training."""
from dataclasses import dataclass

from ..sequence_length import DEFAULT_LOCAL_MAX_LENGTH

CONTEXT_TARGET = DEFAULT_LOCAL_MAX_LENGTH
OPTIMIZERS = ('auto', 'adafactor', 'adamw', 'muon', 'lion', 'mix')
OPTIMIZER_LABELS = {'adafactor': 'Adafactor', 'adamw': 'AdamW', 'muon': 'Muon', 'lion': 'Lion', 'mix': 'Mix'}
OPTIMIZER_REASONS = {
    'adafactor': 'factored state keeps the full-model run within the available VRAM',
    'adamw': 'the SFT baseline fits the chosen precision and GPU layout',
    'muon': 'the CPT-preferred update fits on native BF16 hardware without changing the GPU layout',
}


def optimizer_order(stage, requested, *, muon_available, native_bf16):
    if requested != 'auto':
        return (requested,)
    if stage == 'cpt':
        if muon_available and native_bf16:
            return ('muon', 'adafactor')
        return ('adafactor',)
    return ('adamw', 'adafactor')


def context_lengths(requested, model_limit):
    if requested is not None:
        return (requested,)
    top = min(CONTEXT_TARGET, model_limit)
    first = 1 << max(0, (top - 1).bit_length() - 1)
    values = [top]
    while first >= 64:
        values.append(first)
        first //= 2
    return tuple(values)


@dataclass(frozen=True)
class Candidate:
    optimizer: str
    layout: object


@dataclass(frozen=True)
class Decision:
    max_length: int
    choice: Candidate | None
    candidates: tuple


def pick(candidates, goal, preference):
    def rank(x):
        layout = x.layout
        dtype = {'bf16': 0, 'off': 1, 'fp16': 2}[layout.mixed_precision]
        order = {'ddp': 0, 'single': 1, 'split': 2, 'fsdp2': 3, 'cp': 4, 'cp-fsdp2': 5}
        count = -len(layout.cards) if layout.mode == 'ddp' else len(layout.cards)
        pipeline = (not layout.mp_pipeline) if goal == 'throughput' and layout.mode == 'split' else layout.mp_pipeline
        return (dtype, order[layout.mode], count, preference.index(x.optimizer), pipeline, -layout.spare)

    return min((x for x in candidates if x.layout.spare >= 0 and (goal == 'throughput' or x.layout.mode != 'ddp')),
               key=rank, default=None)


def select_windows(lengths, candidates_at, *, goal, preference, automatic_precision):
    """Preserve a supplied window; otherwise keep the longest safe window that fits."""
    first = fallback = empirical = None
    for length in lengths:
        cases = tuple(candidates_at(length))
        best = pick(cases, goal, preference)
        decision = Decision(length, best, cases)
        if first is None:
            first = decision
        if best is None:
            if empirical is None and goal == 'throughput':
                probes = [x for x in cases if getattr(x.layout, 'probe_only', False)]
                if probes:
                    selected = max(probes, key=lambda x: x.layout.spare)
                    empirical = Decision(length, selected, cases)
            continue
        # Without pinned precision, prefer a smaller safe window over enabling
        # FP16 (which can overflow on BF16-pretrained checkpoints).
        if automatic_precision and best.layout.mixed_precision == 'fp16':
            if fallback is None:
                fallback = decision
        else:
            return decision
    return fallback or empirical or first
