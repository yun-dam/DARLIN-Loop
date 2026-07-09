"""Coordinated multi-zone LLM reasoner.

ONE LLM call sees all 4 zones + the shared AHU + occupancy and proposes 3
actions per zone (temp setpoint, airflow setpoint, damper ratio). Only a joint
call can trade off the shared AHU across zones; per-zone independent calls
structurally cannot.

The LLM is a *proposer* only -- every number it emits is clamped and may be
overridden by coordinator.py/safety.py. Accordingly this module:
  * builds a coordinated prompt (carrying over darlin.py's ramp/smoothness
    guidance at darlin.py:782-783),
  * parses the JSON, validating EACH zone block independently so one malformed
    zone falls back to last-good without voiding the other three.

It deliberately does NOT import darlin.py (that module pulls faiss/langchain/
vertexai at import time). The small provider client below mirrors
DarlinGenerator._call_chat_api (darlin.py:73-89) with lazy imports so this
module -- and its parser -- import and test with no heavy deps and no creds.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional

from config import Config
from state import ACTION_FIELDS, BuildingHistory, BuildingState, ZoneActions
from reasoners import Reasoner
import safety


# --------------------------------------------------------------------------
# Provider client (mirrors darlin.py:73-89; lazy imports).
# --------------------------------------------------------------------------
class LLMClient:
    def __init__(self, cfg: Config):
        self.provider = str(cfg.get("llm.provider", "gemini"))
        self._cfg = cfg
        self._impl: Optional[Callable[[str], str]] = None

    def _init_impl(self) -> Callable[[str], str]:
        cfg = self._cfg
        if self.provider == "gemini":
            import os

            import vertexai
            from vertexai.generative_models import GenerativeModel

            # Prefer an explicit service-account key file if one is present;
            # otherwise fall back to Application Default Credentials (ADC), e.g.
            # `gcloud auth application-default login`.
            cred_path = cfg.get("llm.google_credentials_path")
            creds = None
            if cred_path and os.path.exists(cred_path):
                from google.oauth2 import service_account

                creds = service_account.Credentials.from_service_account_file(
                    cred_path,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
            vertexai.init(
                project=cfg.get("llm.google_project"),
                location=cfg.get("llm.google_location"),
                credentials=creds,  # None => ADC
            )
            model = GenerativeModel(cfg.get("llm.gemini_model_name", "gemini-2.5-pro"))
            return lambda p: model.generate_content(p).text.strip()

        # OpenAI-compatible fallback.
        import os
        import requests

        api_key = os.getenv(str(cfg.get("llm.api_key_env", "AI_API_KEY")))
        if not api_key:
            raise ValueError(f"Missing API key in env '{cfg.get('llm.api_key_env')}'")
        base = str(cfg.get("llm.api_base_url")).rstrip("/")
        model_name = cfg.get("llm.model_name")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        def _call(p: str) -> str:
            resp = requests.post(
                f"{base}/chat/completions",
                headers=headers,
                json={"model": model_name, "stream": False, "messages": [{"role": "user", "content": p}]},
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()

        return _call

    def __call__(self, prompt: str) -> str:
        if self._impl is None:
            self._impl = self._init_impl()
        return self._impl(prompt)


# --------------------------------------------------------------------------
# Prompt construction.
# --------------------------------------------------------------------------
def _zone_trend(history: BuildingHistory, zone: str, n: int = 4) -> str:
    try:
        samples = history.zone(zone).as_list()[-n:]
    except KeyError:
        return "n/a"
    return " -> ".join(f"{o.temperature:.1f}" for o in samples) or "n/a"


def _resolution_line(tl, al, dl) -> str:
    """Tell the LLM the discrete actuator resolution so it proposes on-grid
    values (the safety layer snaps anyway; this just reduces proposal drift).
    Emits nothing for fields left continuous (step 0)."""
    parts = []
    if tl.step > 0:
        parts.append(f"temp_setpoint in {tl.step:g}°C steps")
    if al.step > 0:
        parts.append(f"airflow_setpoint in {al.step:g} steps")
    if dl.step > 0:
        parts.append(f"damper_ratio in {dl.step:g}% steps")
    if not parts:
        return ""
    return (
        "- Discrete resolution: actuators accept only these steps, so emit values "
        "on the grid — " + "; ".join(parts) + ".\n"
    )


def build_coordinated_prompt(
    state: BuildingState, history: BuildingHistory, cfg: Config, literature: str = ""
) -> str:
    target = float(cfg.get("comfort.target_temp_c", 23.0))
    band = float(cfg.get("comfort.band_c", 0.5))
    occ = float(cfg.get("comfort.occupied_threshold", 1.0))
    tl = cfg.action_limit("temp_setpoint")
    al = cfg.action_limit("airflow_setpoint")
    dl = cfg.action_limit("damper_ratio")
    capacity = cfg.ahu_capacity

    # Setback policy parameters (MZOCC).
    setback_on = cfg.setback_enabled
    sb_temp = float(cfg.get("setback.temp_c", target + 2.0))
    sb_flow_af = float(cfg.get("setback.flow_airflow", al.min))
    max_delta = float(cfg.get("coupling.max_adjacent_setpoint_delta_c", 3.0))

    rows: List[str] = []
    header = (
        "Zone | Context | People | Occ-streak | Rec.mode | Temp(°C) | RH(%) | Damper(%) | Airflow act | Airflow set | Setpoint(°C) | Temp trend\n"
        "-----|---------|--------|------------|----------|----------|-------|-----------|-------------|-------------|--------------|-----------"
    )
    for zone in cfg.zones:
        o = state.zones.get(zone)
        ctx = cfg.get(f"zone_context.{zone}", "") or "-"
        if o is None:
            rows.append(f"{zone} | {ctx} | (no reading)")
            continue
        occ_tag = "OCCUPIED" if o.is_occupied(occ) else "empty"
        st_state, st_n = history.occupancy_streak(zone, occ)
        streak = f"{st_state} x{st_n}" if st_state != "none" else "-"
        mode = safety.classify_zone_mode(zone, state, cfg) if setback_on else "-"
        rows.append(
            f"{zone} | {ctx} | {o.people_count:.0f} ({occ_tag}) | {streak} | {mode} | {o.temperature:.1f} | {o.humidity:.0f} | "
            f"{o.damper_ratio:.0f} | {o.airflow_actual:.0f} | {o.airflow_setpoint:.0f} | {o.temp_setpoint:.1f} | "
            f"{_zone_trend(history, zone)}"
        )
    table = header + "\n" + "\n".join(rows)

    # Adjacency (P2): which zones share a virtual boundary -> drives setback mode.
    adj_lines = [f"{z}: {', '.join(cfg.adjacency(z))}" for z in cfg.zones if cfg.adjacency(z)]
    adjacency_block = (
        "## Zone adjacency (shared virtual boundaries)\n" + "\n".join(adj_lines) + "\n\n"
        if adj_lines else ""
    )

    example = {
        "zones": {
            zone: {"temp_setpoint": target, "airflow_setpoint": round(al.min + 0.4 * (al.max - al.min)),
                   "damper_ratio": 50, "reason": "brief per-zone rationale"}
            for zone in cfg.zones
        },
        "reason": "overall coordination rationale across the shared AHU",
    }

    if setback_on:
        obj2 = (
            "2. Occupancy-driven SETBACK — do NOT simply shut empty zones off (that makes the occupied "
            "zone's air jet converge, leaks cool air across boundaries, and slows cooling). Follow the "
            "Rec.mode column:\n"
            f"   - setback_flow (empty, ADJACENT to an occupied zone): keep LOW but non-zero airflow "
            f"(~{sb_flow_af:.0f}) and a setpoint within {max_delta:.1f}°C of the occupied target, so its jet "
            "supports the neighbor and cool air doesn't leak.\n"
            f"   - setback_temp (empty, NOT adjacent to any occupied zone): raise setpoint to ~{sb_temp:.0f}°C "
            "and cut airflow to minimum.\n"
        )
    else:
        obj2 = "2. Occupancy-driven savings: let EMPTY zones drift warmer and cut their airflow/damper to save energy.\n"

    return (
        "# Coordinated Micro-Zone HVAC Controller\n\n"
        "You control ONE physical room divided into conceptual micro-zones, each served by its own VAV "
        "terminal but sharing a SINGLE air handler (AHU). Decide 3 actions for EVERY zone together so the "
        "shared AHU is balanced.\n\n"
        "## Objective (in priority order)\n"
        "1. Comfort where it matters: keep OCCUPIED zones within "
        f"{target - band:.1f}–{target + band:.1f}°C and adequately ventilated (airflow scales with people).\n"
        + obj2
        + "3. Coordinate the shared AHU: the sum of zone airflow setpoints must stay within the AHU capacity "
        f"of {capacity:.0f}. Prioritize airflow to the most-occupied zones.\n\n"
        "## Constraints (a downstream safety layer also enforces these; respect them anyway)\n"
        f"- Smooth transitions / ramp: never move any setpoint by more than its per-step limit "
        f"(temp {tl.max_ramp_per_tick:.1f}°C, airflow {al.max_ramp_per_tick:.0f}, damper {dl.max_ramp_per_tick:.0f}%). "
        "Extreme jumps cause compressor short-cycling and loss of control.\n"
        f"- Bounds: temp_setpoint ∈ [{tl.min:.0f},{tl.max:.0f}]°C, airflow_setpoint ∈ [{al.min:.0f},{al.max:.0f}], "
        f"damper_ratio ∈ [{dl.min:.0f},{dl.max:.0f}]%.\n"
        + _resolution_line(tl, al, dl)
        + "\n"
        f"AHU supply air temperature (shared): {state.ahu_supply_temp:.1f}°C\n\n"
        + adjacency_block
        + "## Current Zone States\n"
        f"{table}\n\n"
        + (f"## Reference Strategies from Literature\n{literature.strip()}\n\n" if literature.strip() else "")
        + "## Response Format\n"
        "Return VALID JSON exactly in this shape (one block per zone, all 3 numeric actions + a short reason):\n"
        f"{json.dumps(example, indent=2)}\n"
    )


# --------------------------------------------------------------------------
# Response parsing + per-zone-independent validation.
# --------------------------------------------------------------------------
def _extract_json(text: str) -> dict:
    """Mirror of darlin.py:91-95 extract_json_from_text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError("No JSON object found in text.")


def _finite_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def parse_llm_response(text: str, cfg: Config) -> Dict[str, ZoneActions]:
    """Return valid per-zone proposals. Invalid/missing zones are omitted so the
    coordinator can fall back to last-good for exactly those zones."""
    data = _extract_json(text)
    zones_blob = data.get("zones", {}) if isinstance(data, dict) else {}
    overall = data.get("reason", "") if isinstance(data, dict) else ""

    out: Dict[str, ZoneActions] = {}
    for zone in cfg.zones:
        block = zones_blob.get(zone)
        if not isinstance(block, dict):
            continue
        if not all(_finite_number(block.get(f)) for f in ACTION_FIELDS):
            continue  # this zone malformed -> skip, coordinator falls back
        out[zone] = ZoneActions(
            zone=zone,
            temp_setpoint=float(block["temp_setpoint"]),
            airflow_setpoint=float(block["airflow_setpoint"]),
            damper_ratio=float(block["damper_ratio"]),
            source="llm",
            reason=str(block.get("reason", "") or overall),
        )
    return out


# --------------------------------------------------------------------------
# Reasoner.
# --------------------------------------------------------------------------
def check_ready(cfg: Config) -> None:
    """Raise if the configured provider's prerequisites are absent, so callers
    (make_reasoner) can fall back to the rule-based reasoner instead of silently
    fail-safing every tick. Does not import heavy deps or contact the provider."""
    import importlib.util
    import os

    provider = str(cfg.get("llm.provider", "gemini"))
    if provider == "gemini":
        for mod in ("vertexai", "google.oauth2"):
            if importlib.util.find_spec(mod) is None:
                raise RuntimeError(f"gemini provider unavailable: '{mod}' not installed")
        creds = cfg.get("llm.google_credentials_path")
        if creds and os.path.exists(creds):
            return  # explicit service-account key present
        # No key file -> require Application Default Credentials (ADC), e.g.
        # `gcloud auth application-default login`. Resolving ADC is lightweight
        # (no Vertex call), so this stays a cheap readiness check.
        try:
            import google.auth

            google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        except Exception as e:
            raise RuntimeError(
                f"gemini provider unavailable: no service-account key at '{creds}' "
                "and no Application Default Credentials found "
                "(run `gcloud auth application-default login`): " + str(e)
            )
    else:
        if importlib.util.find_spec("requests") is None:
            raise RuntimeError("openai provider unavailable: 'requests' not installed")
        if not os.getenv(str(cfg.get("llm.api_key_env", "AI_API_KEY"))):
            raise RuntimeError("openai provider unavailable: API key env not set")


class LLMReasoner(Reasoner):
    def __init__(self, cfg: Config, client: Optional[Callable[[str], str]] = None, retriever=None):
        self.cfg = cfg
        if client is None:
            # Verify prerequisites at construction so an unavailable LLM degrades
            # to the rule-based reasoner rather than fail-safing forever.
            check_ready(cfg)
        # A client can be injected for tests; otherwise a real provider client is
        # created lazily (its first CALL contacts the provider, not construction).
        self.client = client or LLMClient(cfg)
        # --- RAG DISABLED (testing prompt against real-time data only) ---
        # Optional literature RAG; no-ops when disabled/unavailable. Commented
        # out so the prompt is built purely from live zone state, with no
        # literature retrieval. Restore to re-enable RAG.
        # if retriever is None:
        #     from literature import LiteratureRAG
        #     retriever = LiteratureRAG(cfg)
        self.retriever = retriever

    def propose(self, state: BuildingState, history: BuildingHistory, cfg: Config) -> Dict[str, ZoneActions]:
        # --- RAG DISABLED --- always empty; prompt uses live state only.
        literature = ""
        # try:
        #     literature = self.retriever.retrieve(state)
        # except Exception as e:  # literature is best-effort, never block control
        #     print(f"[reasoning] literature retrieval skipped ({e})")
        prompt = build_coordinated_prompt(state, history, cfg, literature=literature)
        reply = self.client(prompt)
        return parse_llm_response(reply, cfg)
