"""Closed-loop learned tactical controller with independent safety fallback."""
from __future__ import annotations

import time

import numpy as np

from ..exploration import POLICIES
from .hybrid_policy import HybridController
from .observations import candidate_actions, encode_action, observable_context
from .safety import filter_actions


class LearnedController:
    policy_label = "learned_mlp"

    def __init__(self, checkpoint_path: str, decision_interval_s: float = 60.0,
                 dwell_s: float = 45.0, hysteresis: float = 0.35):
        import torch
        from .model import AutonomyValueModel
        self.checkpoint_path = checkpoint_path
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.payload = payload
        self.model = AutonomyValueModel(payload["input_dim"], *payload["hidden"])
        self.model.load_state_dict(payload["model_state"]); self.model.eval()
        self.mean = np.asarray(payload["feature_mean"], dtype=np.float32)
        self.std = np.asarray(payload["feature_std"], dtype=np.float32)
        self.decision_interval_s = decision_interval_s
        self.dwell_s = dwell_s; self.hysteresis = hysteresis
        self.last_decision_s = -999.0; self.previous_action = "NONE"
        self.mode = "learned_mlp"; self.decision_log = []
        self.latencies_ms = []; self.fallback = HybridController()

    def update(self, sim, t: float) -> None:
        # Physical safety remains in the V4 engine.  The fallback hybrid is
        # only used if inference fails or produces invalid output.
        pass

    def choose_target(self, sim, t: float):
        if t - self.last_decision_s < self.decision_interval_s and sim.target is not None:
            return sim.target
        actions = candidate_actions(sim, t)
        feasible, rejected = filter_actions(sim, actions, t)
        ctx = observable_context(sim, t, self)
        # Tactical semantics: WAIT/STOP are human-yield/safety actions, not
        # idle exploration actions.  Mask them unless a tracked person is
        # actually in conflict or no movement candidate is feasible.
        has_movement = any(a.target is not None for a in feasible)
        if has_movement and ctx["conflict_ttc"] >= 3.0:
            feasible = [a for a in feasible if a.action_type not in ("WAIT", "STOP")]
        elif has_movement:
            feasible = [a for a in feasible if a.action_type != "STOP"]
        features = np.stack([encode_action(sim,a,ctx) for a in feasible])
        start = time.perf_counter()
        try:
            import torch
            with torch.no_grad():
                z = (features-self.mean)/self.std
                if not np.all(np.isfinite(z)):
                    raise ValueError("non-finite feature vector")
                # Clip extreme standardized values rather than abandoning
                # tactical control for one rare/constant feature.
                z = np.clip(z, -10.0, 10.0)
                predictions = self.model(torch.tensor(z)).numpy()
            if not np.all(np.isfinite(predictions)):
                raise ValueError("non-finite model output")
        except Exception as exc:
            sim.metrics["safety_overrides"] += 1
            self.decision_log.append({"t_s":t,"fallback":str(exc)})
            self.last_decision_s = t
            return None
        latency = (time.perf_counter()-start)*1000
        self.latencies_ms.append(latency)
        order = np.argsort(-predictions)
        chosen = feasible[int(order[0])]
        # Hysteresis: retain current target unless the model prefers another
        # action by a margin after minimum dwell.
        if sim.target is not None and t-self.last_decision_s < self.dwell_s:
            chosen = next((a for a in feasible if a.cell == sim.target.cell), chosen)
        else:
            current = next((i for i,a in enumerate(feasible)
                            if sim.target is not None and a.cell == sim.target.cell), None)
            if current is not None and predictions[order[0]] < predictions[current] + self.hysteresis:
                chosen = feasible[current]
        if rejected:
            sim.metrics["unsafe_actions_proposed"] += len(rejected)
            sim.metrics["unsafe_actions_rejected"] += len(rejected)
            sim.metrics["safety_overrides"] += len(rejected)
        sim.metrics["learned_decisions"] += 1
        sim.metrics["inference_latency_ms_mean"] = float(np.mean(self.latencies_ms))
        sim.metrics["inference_latency_ms_p95"] = float(np.percentile(self.latencies_ms,95))
        self.previous_action = chosen.action_type
        self.last_decision_s = t
        self.decision_log.append({
            "t_s":t, "chosen":chosen.action_id,
            "candidates":[{"action":a.action_id,"predicted_utility":float(p),
                           "feasible":a.feasible,"reason":a.reason}
                          for a,p in zip(feasible,predictions)],
            "rejected":[{"action":a.action_id,"reason":a.reason} for a in rejected],
            "latency_ms":latency})
        return execute_action(sim, chosen, t)


def execute_action(sim, action, t: float):
    """Execute a tactical action through existing simulator mechanisms."""
    if action.target is not None:
        return action.target
    if action.action_type in ("WAIT", "YIELD", "STOP"):
        sim.forced_wait_until = t + min(action.estimated_duration_s, 60.0)
        sim.target = None; sim.last_failed_decision_s = t
        return None
    if action.action_type == "DEFER":
        sim._defer_checkpoint(action.target_id, t, "learned/hybrid deferral")
        return None
    if action.action_type == "ESCALATE":
        if t >= sim.escalation_cooldown_until:
            sim.metrics["interventions"] += 1; sim.metrics["escalations"] += 1
            sim.metrics["decision_outcomes_escalate"] += 1
            sim.escalation_cooldown_until = t + 300
        sim.forced_wait_until = t + 30; sim.target = None
        return None
    return None
