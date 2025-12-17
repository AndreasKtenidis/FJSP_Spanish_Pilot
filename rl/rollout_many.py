# FJSP_Spanish_Pilot/rl/rollout_many.py
from __future__ import annotations
import torch
from torch.distributions import Categorical

from utils.tensors import hetero_to_device, obs_to_device

NOOP_ID = -1

# --- helper: apply hard fixes from tails when a roll is detected 
def _maybe_apply_tails_on_roll(env, window_tails, prev_window, new_window):
    """If window changed and we have tails, promote them to HARD op2slot fixes."""
    try:
        if (prev_window is not None) and (new_window is not None) and (prev_window != new_window) and window_tails:
            fix_topk = int(getattr(env, "fix_topk_slots", 2))  
            try:
                env._apply_fixes_from_tail(window_tails, fix_topk_slots=fix_topk)
                env._log_jsonl({
                    "type": "tail_promote",
                    "prev_window": [float(prev_window[0]), float(prev_window[1])],
                    "new_window":  [float(new_window[0]),  float(new_window[1])],
                    "tails_promoted": len(window_tails),
                    "fix_topk_slots": fix_topk
                })
            finally:
                window_tails.clear()
    except Exception as e:
        try:
            env._log_jsonl({"type": "tail_promote_error", "err": str(e)})
        except Exception:
            pass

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
            
            obs_cpu = obs                     
            obs_dev  = obs_to_device(obs_cpu, device)


            # ---- Encode & value 
            data = obs_builder.build_heterodata(env.g, obs_dev)
            data = hetero_to_device(data, device)
            h, op_emb, slot_emb, mach_emb = model.encode(data)
            V = model.value(h).detach()

            # NOOP if doesn't exists valid actions 
            no_valid = (obs_cpu.valid_mask.numel() == 0) or (not obs_cpu.valid_mask.any().item())
            if no_valid:
                next_obs, r, done, info = env.noop_step(obs_cpu, penalty=getattr(env, "noop_penalty", -0.1))

                # detect roll robustly 
                prev_window = curr_window
                new_window = None
                try:
                    if isinstance(info, dict) and ("window" in info):
                        new_window = info["window"]
                    else:
                        wl1, wu1 = env._current_window()
                        new_window = (wl1, wu1)
                except Exception:
                    new_window = prev_window

                try:
                    wl, wu = env._current_window()
                    now_min = float(getattr(obs_cpu, "now", env.now))
                    rem = float(wu) - now_min
                    tail_margin = float(getattr(env, "tail_margin_min", 20.0))
                    if rem <= tail_margin:
                        last_tail_win = window_tails[-1].window if (window_tails and hasattr(window_tails[-1], "window")) else None
                        if last_tail_win != (wl, wu):
                            window_tails.append(obs_cpu)
                except Exception:
                    pass

                
                _maybe_apply_tails_on_roll(env, window_tails, prev_window, new_window)
                curr_window = new_window

                transitions.append({
                    "obs": obs_cpu,  
                    "action": torch.tensor(NOOP_ID, dtype=torch.long),
                    "logp_old": torch.tensor(0.0, device="cpu"),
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
                obs_dev.action_ids,
                obs_dev.valid_mask
            )

            # Fallback NOOP on invalid logits

            if logits.numel() > 0 and torch.isfinite(logits).any().item():
                slot_dist = obs_dev.slot_feats[obs_dev.action_ids[:, 1], 3]
                slot_dist = slot_dist.to(logits.device)
                lag_scale  = float(getattr(env, "lag_scale_min", 360.0))
                lambda_lag = float(getattr(env, "lambda_lag", 0.5))
                logits = logits - lambda_lag * (slot_dist / max(1.0, lag_scale))

            if logits.numel() == 0 or (not torch.isfinite(logits).any().item()):
                next_obs, r, done, info = env.noop_step(obs_cpu, penalty=getattr(env, "noop_penalty", -0.1))

                prev_window = curr_window
                new_window = None
                try:
                    if isinstance(info, dict) and ("window" in info):
                        new_window = info["window"]
                    else:
                        wl1, wu1 = env._current_window()
                        new_window = (wl1, wu1)
                except Exception:
                    new_window = prev_window

               
                try:
                    wl, wu = env._current_window()
                    now_min = float(getattr(obs_cpu, "now", env.now))
                    rem = float(wu) - now_min
                    tail_margin = float(getattr(env, "tail_margin_min", 20.0))
                    if rem <= tail_margin:
                        last_tail_win = window_tails[-1].window if (window_tails and hasattr(window_tails[-1], "window")) else None
                        if last_tail_win != (wl, wu):
                            window_tails.append(obs_cpu)
                except Exception:
                    pass

                
                _maybe_apply_tails_on_roll(env, window_tails, prev_window, new_window)
                curr_window = new_window

                transitions.append({
                    "obs": obs_cpu,
                    "action": torch.tensor(NOOP_ID, dtype=torch.long),
                    "logp_old": torch.tensor(0.0, device="cpu"),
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
            biased_candidates = torch.zeros(0, dtype=torch.bool, device=logits.device)
            if soft_map and torch.isfinite(logits).all().item():
                slot_mids = [env.g.slots[sid].machine_id for sid in obs_cpu.slot_ids]
                action_ids_t = obs_cpu.action_ids  
                A = int(action_ids_t.size(0))
                bias = torch.zeros(A, dtype=torch.float32, device=logits.device)
                for a in range(A):
                    oi, sj = action_ids_t[a].tolist()
                    if not (0 <= oi < len(obs_cpu.op_ids)) or not (0 <= sj < len(slot_mids)):
                        continue
                    op_id = obs_cpu.op_ids[oi]
                    mid_target = slot_mids[sj]
                    fixed_mid = soft_map.get(op_id, None)
                    if fixed_mid is not None and mid_target == fixed_mid:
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

            next_obs, r, done, info = env.step(int(a_id.item()), obs_cpu)

            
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
                    "decision_min": float(getattr(obs_cpu, "now", 0.0)),
                    "beta": float(getattr(env, "softfix_beta", 1.5)),
                    "mean_beta_applied": float(log_mean_beta),
                    "selected_biased": bool(selected_biased)
                })
            except Exception:
                pass

           
            prev_window = curr_window 
            new_window = None
            try:
                if isinstance(info, dict) and ("window" in info):
                    new_window = info["window"]
                else:
                    wl1, wu1 = env._current_window()
                    new_window = (wl1, wu1)
            except Exception:
                new_window = prev_window

            
            try:
                wl, wu = env._current_window()
                now_min = float(getattr(obs_cpu, "now", env.now))
                rem = float(wu) - now_min
                tail_margin = float(getattr(env, "tail_margin_min", 20.0))
                if rem <= tail_margin:
                    last_tail_win = window_tails[-1].window if (window_tails and hasattr(window_tails[-1], "window")) else None
                    if last_tail_win != (wl, wu):
                        window_tails.append(obs_cpu)
            except Exception:
                pass

            
            _maybe_apply_tails_on_roll(env, window_tails, prev_window, new_window)
            curr_window = new_window

            
            transitions.append({
                "obs": obs_cpu,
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
