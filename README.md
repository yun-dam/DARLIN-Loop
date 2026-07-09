# DARLIN — Microzonal (4-Zone) Control

This is the re-architecture of DARLIN from an **EnergyPlus-simulation** cooling
controller into a **real-BMS, coordinated, occupancy-driven** controller for one
physical room split into **4 conceptual micro-zones** (VAV terminals, not walls).

It runs alongside the original EnergyPlus code (`darlin.py`, `energyplus_plugin.py`,
`run_simulation.py`), which is unchanged. The new stack is a separate entry point.

## What changed vs. the original

| | Original DARLIN | Microzonal DARLIN |
|---|---|---|
| Runtime | Inside EnergyPlus (sim timestep) | Own process, **wall-clock** loop |
| Data source | EnergyPlus sensor handles | **Real BMS** (pluggable driver) |
| Observation / zone | 4-tuple `(T_out,T_in,T_set,energy)` | **9 signals** (people, damper, humidity, temp, AHU supply, airflow act/set, setpoint) |
| Action / zone | 1 (cooling setpoint) | **3** (temp setpoint, airflow setpoint, damper ratio) |
| Decision | 5 zones, independent | 4 zones, **one coordinated LLM call** + deterministic feasibility |
| Objective | Energy savings in comfort band | **Occupancy-driven comfort + shared-AHU coordination** (energy secondary) |

## Architecture

```
control_loop.py  (wall-clock tick)
   │  read_all_zones()                      ── bms/driver.py  → mock | energyplus | real
   ▼
BuildingState (state.py: 4×ZoneObservation + shared AHU)
   │  reasoner.propose()                    ── reasoners.py (rule-based) | reasoning.py (LLM)
   ▼                                            └─ literature.py (optional PDF RAG, off by default)
proposals {zone: ZoneActions}
   │  coordinator.coordinate()              ── the LLM only PROPOSES
   ▼                                            deterministic layer GUARANTEES feasibility:
final {zone: ZoneActions}                       safety.py = clamps, ramp limits, AHU capacity,
   │  verify_write()  (if write_enabled)         comfort override, staleness, read-back
   ▼
BMS  +  logs/microzone_loop_*.jsonl
```

**Key safety principle:** the LLM is a *proposer*. Every number it emits is
ramp-limited, bound-clamped, AHU-capacity-scaled, and may be overridden by an
occupancy comfort guardrail before it can reach hardware — all in `safety.py` /
`coordinator.py`, none of it trusted to the LLM.

## Run it

Everything except the real BMS / EnergyPlus drivers runs with **only PyYAML + stdlib**.

```bash
# dry-run (default: write_enabled=false) against the mock driver
python control_loop.py --ticks 6 --interval 0

# run continuously (Ctrl-C to stop)
python control_loop.py
```

Watch `logs/microzone_loop_<ts>.jsonl` — one JSON record per tick with full
state, chosen actions (+ provenance and clamp/override notes), and write results.

## Configure

All tunables live in `config.yaml`: zones, comfort band, per-action bounds +
ramp limits, AHU airflow capacity, staleness/read-back tolerances, the LLM
provider, and the **`loop.write_enabled` kill switch** (keep `false` until
commissioning). See inline comments there.

## Test

No BMS, no LLM, no EnergyPlus needed:

```bash
python tests/test_safety.py          # clamps, ramp, AHU scaling, comfort override, staleness, coordinator
python tests/test_control_loop.py    # dry-run + write-enabled loop, read-back rejection, stale fail-safe
python tests/test_reasoning.py       # coordinated prompt + per-zone-independent JSON validation
```

## Status by phase

| Phase | Module(s) | State |
|---|---|---|
| 1 Contracts | `state.py`, `config.py`, `config.yaml` | ✅ done + tested |
| 2 Driver + mock | `bms/driver.py`, `bms/mock.py` | ✅ done + tested |
| 3 Safety + coordinator | `safety.py`, `coordinator.py` | ✅ done + tested |
| 4 Control loop | `control_loop.py`, `reasoners.py` | ✅ done + tested (dry-run & write-enabled vs mock) |
| 5 Coordinated LLM | `reasoning.py` | ✅ done; parser tested offline (needs creds for a live call) |
| 6 Literature RAG | `literature.py` | ✅ bridge wired, off by default; live retrieval needs faiss/langchain + index |
| 7 EnergyPlus driver | `bms/energyplus.py` | ⏳ documented scaffold; needs local EnergyPlus/pyenergyplus |
| 8 Real BMS driver | `bms/real.py` | ⛔ blocked on protocol + point map (fill `bms.point_map`) |

## Before going live (Phase 8)

Confirm the BMS **protocol** (BACnet/REST/DB) and the **point map** for the 9
read points + 3 write points per zone, plus AHU fan/airflow capacity. Fill
`bms.point_map` in `config.yaml`, implement `bms/real.py`, then commission with
`write_enabled: false` (diff intended vs. observed) before enabling writes on a
single non-critical zone with read-back verification.
