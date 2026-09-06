# Architecture Guardrails

NO EXCEPTIONS.

DO NOT MODIFY THIS FILE.

This file is the permanent architecture contract for the project. Future cleanup,
refactoring, RTL generation, OpenLane work, or software experiments must preserve
these guardrails exactly. If the implementation conflicts with this file, fix
the implementation. Do not weaken, rewrite, delete, rename, or reinterpret this
file to make a shortcut look valid.

If a proposed change violates this file, stop.

## Primary Target

```text
local graph
+ local physical compute
+ correct behavior
+ GDS success
```

This project is not satisfied by a sequential scanner that merely simulates a
local graph over time.

## Software Target

```text
real/sim environment
+ active-inference / predictive-coding loop
+ five roles:
  encoder
  decoder
  transition/world model
  policy Q(a|s)
  value/G preference model
+ batch size 1 / memory size 1 for online adaptation where claimed
+ fixed/prelearned G allowed when explicitly stated
+ fixed/source policy allowed when explicitly stated
+ plastic encoder/decoder/transition for online world-model adaptation
+ policy plasticity only if it improves behavior or does not damage it
+ no fake "solved" claim from artifact fitting alone
```

## Hardware Target

```text
same artifact
-> local-neighbor manifest
-> local physical compute RTL
-> RTL verification
-> OpenLane/GDS
```

Final hardware must use:

```text
local neuron cores or local tile cores
state stored near compute
weights stored near compute
sparse local-neighbor edges
no one/few central datapaths scanning the whole role as the final architecture
```

## Reference RTL Boundary

Sequential/state-bank RTL is allowed only as:

```text
reference behavior
comparison target
fallback sanity check
```

It is not the final efficiency architecture unless the user explicitly changes
the architecture target.

If routing/GDS pressure makes local physical compute hard, do not silently
replace it with sequential scanner hardware.

## Required Verification Ladder

```text
Python behavior works
-> artifact exported
-> reference RTL generated
-> local physical compute RTL generated
-> local physical compute RTL == reference RTL
-> five-role engine wrapper passes
-> role/engine GDS passes
```

## Claims Must Stay Exact

No claim is valid unless it states exactly which of these passed:

```text
Python behavior
batch1/memory1 status
fixed G / learned G status
fixed policy / plastic policy status
RTL equivalence
GDS routing
DRC/timing/antenna
```

Never blur:

```text
behavior solved
RTL equivalence passed
GDS routed
antenna/timing/DRC status
fixed G vs learned G
fixed policy vs plastic policy
batch1/memory1 vs replay/minibatch
```

## Core Goal

Build a hardware inference engine for active-inference / predictive-coding
agents aimed at robust sensorimotor adaptation in Moravec-style tasks.

Do not optimize only for "it routes."
Do not replace the intended local physical compute story with sequential
simulation hardware without explicitly saying so.
Do not add unrelated alternate flows.
Do not create a maze of files.
Preserve the simplest Python -> artifact -> RTL -> verification -> GDS path.

NO EXCEPTIONS.
