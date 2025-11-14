# FJSP_Spanish_Pilot/rl/rollout_many.py
from __future__ import annotations
import torch
from torch.distributions import Categorical

NOOP_ID = -1

@torch.no_grad()
def rollout_many(env, model, obs_builder, target_steps: int, max_ep_len: int, device: str = "cpu"):
    transitions = []
    window_tails = []
    total_steps = 0
    episodes = 0
    total_reward_sum = 0.0

    model.eval()

    while total_steps < target_steps:
        obs = env.reset()
        ep_steps = 0
        ep_reward = 0.0

        # Track current window to detect rolls
        try:
            wl0, wu0 = env._current_window()
            curr_window = (wl0, wu0)
        except Exception:
            curr_window = None

        for _ in range(max_ep_len):
            # ---- Encode & value ----
            data = obs_builder.build_heterodata(env.g, obs).to(device)
            h, op_emb, slot_emb, mach_emb = model.encode(data)
            V = model.value(h).detach()

            # NOOP if no valid actions
            no_valid = (obs.valid_mask.numel() == 0) or (not obs.valid_mask.any().item())
            if no_valid:
                next_obs, r, done, info = env.noop_step(obs, penalty=getattr(env, "noop_penalty", -0.1))

                # If window rolled, remember tail obs for downstream heuristics
                if isinstance(info, dict) and ("window" in info) and (curr_window is not None) and (info["window"] != curr_window):
                    window_tails.append(obs)
                    curr_window = info["window"]

                transitions.append({
                    "obs": obs,
                    "action": torch.tensor(NOOP_ID, dtype=torch.long),
                    "logp_old": torch.tensor(0.0, device=device),
                    "value_old": V.detach().clone().to("cpu"),
                    "reward": float(r),
                    "done": bool(done),
                    "is_noop": True
                })
                total_steps += 1
                ep_steps += 1
                ep_reward += float(r)
                obs = next_obs
                if done or total_steps >= target_steps:
                    break
                continue

            # Normal action: policy logits
            logits = model.pairwise_logits(
                op_emb, slot_emb,
                obs.action_ids.to(device),
                obs.valid_mask.to(device)
            )

            # Fallback NOOP on invalid logits
            if logits.numel() == 0 or (not torch.isfinite(logits).any().item()):
                next_obs, r, done, info = env.noop_step(obs, penalty=getattr(env, "noop_penalty", -0.1))

                if isinstance(info, dict) and ("window" in info) and (curr_window is not None) and (info["window"] != curr_window):
                    window_tails.append(obs)
                    curr_window = info["window"]

                transitions.append({
                    "obs": obs,
                    "action": torch.tensor(NOOP_ID, dtype=torch.long),
                    "logp_old": torch.tensor(0.0, device=device),
                    "value_old": V.detach().clone().to("cpu"),
                    "reward": float(r),
                    "done": bool(done),
                    "is_noop": True
                })
                total_steps += 1
                ep_steps += 1
                ep_reward += float(r)
                obs = next_obs
                if done or total_steps >= target_steps:
                    break
                continue

            # SOFT bias (bias-only, never eligibility constraint) 
            # Active soft fixes are already TTL-filtered inside env.get_active_soft_fixes()
            soft_map = getattr(env, "get_active_soft_fixes", lambda: {})()
            log_mean_beta = 0.0
            biased_candidates = torch.zeros(0, dtype=torch.bool, device=device)

            if soft_map and torch.isfinite(logits).all().item():
                # Resolve slot -> machine mapping directly from graph snapshot
                slot_mids = [env.g.slots[sid].machine_id for sid in obs.slot_ids]

                action_ids_t = obs.action_ids.to(device)
                A = int(action_ids_t.size(0))
                bias = torch.zeros(A, dtype=torch.float32, device=device)

                for a in range(A):
                    oi, sj = action_ids_t[a].tolist()
                    # Guard index bounds
                    if not (0 <= oi < len(obs.op_ids)) or not (0 <= sj < len(slot_mids)):
                        continue

                    op_id = obs.op_ids[oi]
                    mid_target = slot_mids[sj]

                    fixed_mid = soft_map.get(op_id, None)
                    if fixed_mid is None:
                        continue

                    # Bias if this action places op_id on its preferred machine
                    if mid_target == fixed_mid:
                        bias[a] = 1.0

                BETA = float(getattr(env, "softfix_beta", 1.5))
                if (BETA != 0.0) and bias.any():
                    logits = logits + BETA * bias
                    biased_candidates = (bias > 0)
                    log_mean_beta = float((BETA * bias[biased_candidates]).mean().item())
                else:
                    log_mean_beta = 0.0

            # ----- sample action -----
            dist = Categorical(logits=logits)
            a_id = dist.sample()
            logp = dist.log_prob(a_id)

            next_obs, r, done, info = env.step(int(a_id.item()), obs)

            # Log whether the sampled action received bias
            selected_biased = False
            try:
                if isinstance(biased_candidates, torch.Tensor):
                    ai = int(a_id.item())
                    if 0 <= ai < biased_candidates.numel():
                        selected_biased = bool(biased_candidates[ai].item())
            except Exception:
                selected_biased = False

            try:
                env._log_jsonl({
                    "type": "policy_bias",
                    "episode_id": int(getattr(env, "episode_id", -1)),
                    "decision_min": float(getattr(obs, "now", 0.0)),
                    "beta": float(getattr(env, "softfix_beta", 1.5)),
                    "mean_beta_applied": float(log_mean_beta),
                    "selected_biased": bool(selected_biased)
                })
            except Exception:
                pass

            # Detect window roll after action
            if isinstance(info, dict) and ("window" in info) and (curr_window is not None) and (info["window"] != curr_window):
                window_tails.append(obs)
                curr_window = info["window"]

            transitions.append({
                "obs": obs,
                "action": a_id.detach().to("cpu"),
                "logp_old": logp.detach().to("cpu"),
                "value_old": V.detach().to("cpu"),
                "reward": float(r),
                "done": bool(done),
                "is_noop": False
            })
            total_steps += 1
            ep_steps += 1
            ep_reward += float(r)
            obs = next_obs

            if done or total_steps >= target_steps:
                break

        episodes += 1
        total_reward_sum += ep_reward

    stats = {
        "episodes": episodes,
        "steps": total_steps,
        "avg_ep_reward": total_reward_sum / max(1, episodes),
    }
    return transitions, total_steps, stats, window_tails
