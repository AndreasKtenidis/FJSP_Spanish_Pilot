# FJSP_Spanish_Pilot/rl/rollout_many.py
from __future__ import annotations
import torch
from torch.distributions import Categorical

from FJSP_Spanish_Pilot.utils.tensors import hetero_to_device, obs_to_device

NOOP_ID = -1

def _maybe_apply_tails_on_roll(env, window_tails, prev_window, new_window):
    try:
        if (prev_window is not None) and (new_window is not None) and (prev_window != new_window):
           
            fix_topk = int(getattr(env, "fix_topk_slots", 2))
            try:
                env._apply_fixes_from_tail(window_tails, fix_topk_slots=fix_topk)
                env._log_jsonl({...})
            finally:
                window_tails.clear()

            try:
                env._clear_soft_on_window_roll(prev_window[0], prev_window[1], new_window[0], new_window[1])
            except Exception as e:
                env._log_jsonl({"type":"soft_roll_cleanup_error", "err": str(e)})
    except Exception as e:
        try: env._log_jsonl({"type": "tail_promote_error", "err": str(e)})
        except: pass

@torch.no_grad()
def rollout_many(env, model, obs_builder, target_steps: int, max_ep_len: int, device: str = "cpu"):
    transitions = []
    window_tails = []
    total_steps = 0
    episodes = 0
    total_reward_sum = 0.0

    last_next_obs = None
    last_done = False

    model.eval()

    
    obs = env.reset(clear_hard=False, preserve_soft=True, keep_window=True)

    while total_steps < target_steps:

        ep_steps = 0
        ep_reward = 0.0

        # Track current window
        try:
            wl0, wu0 = env._current_window()
            curr_window = (wl0, wu0)
        except Exception:
            curr_window = None

        for _ in range(max_ep_len):
            # ---- Encode & value ----
            obs_cpu = obs
            obs_dev = obs_to_device(obs_cpu, device)

            # HeteroData (gpu + cpu snapshot)
            data = obs_builder.build_heterodata(env.g, obs_dev)
            data = hetero_to_device(data, device)
            data_cpu = obs_builder.build_heterodata(env.g, obs_cpu)
            data_cpu = hetero_to_device(data_cpu, "cpu")
            for nt in data_cpu.node_types:
                if hasattr(data_cpu[nt], "x") and isinstance(data_cpu[nt].x, torch.Tensor):
                    data_cpu[nt].x = data_cpu[nt].x.detach()
            for rel in data_cpu.edge_types:
                ei = data_cpu[rel].get("edge_index", None)
                if isinstance(ei, torch.Tensor):
                    data_cpu[rel].edge_index = ei.detach()

            h, op_emb, slot_emb, mach_emb = model.encode(data)
            V = model.value(h).detach()

            # slot -> machine mapping snapshot (cpu)
            try:
                slot_mids = [env.g.slots[sid].machine_id for sid in obs_cpu.slot_ids]
                slot2mach_idx = torch.tensor(
                    [obs_cpu.idx_maps["machine"][mid] for mid in slot_mids],
                    dtype=torch.long, device="cpu"
                )
            except Exception:
                slot2mach_idx = None
                slot_mids = None

            # ---- NOOP branch (no valid actio
            no_valid = (obs_cpu.valid_mask.numel() == 0) or (not obs_cpu.valid_mask.any().item())
            if no_valid:
                next_obs, r, done, info = env.noop_step(obs_cpu, penalty=getattr(env, "noop_penalty", -0.1))

                # detect roll
                prev_window = curr_window
                try:
                    if isinstance(info, dict) and ("window" in info):
                        new_window = info["window"]
                    else:
                        wl1, wu1 = env._current_window()
                        new_window = (wl1, wu1)
                except Exception:
                    new_window = prev_window

                # tail capture near window end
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
                    "data": data_cpu,
                    "slot2mach_idx": slot2mach_idx,
                    "slot_mids": slot_mids,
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

                last_next_obs = next_obs
                last_done = bool(done)

                if done:
                    
                    episodes += 1
                    total_reward_sum += ep_reward
                    obs = env.reset(clear_hard=False, preserve_soft=True, keep_window=True)
                    break  
                if total_steps >= target_steps:
                    return _finalize(transitions, total_steps, episodes, total_reward_sum, last_next_obs, model, obs_builder, env, device, window_tails)

                continue  

            # ---- Valid actions: logits & bias ----
            action_ids_t = obs_dev.action_ids.to(op_emb.device)
            valid_mask_t = obs_dev.valid_mask.to(op_emb.device)
            try:
                wait2glob = torch.tensor(
                    [obs_cpu.idx_maps["op"][oid] for oid in obs_cpu.op_ids],
                    dtype=torch.long, device=op_emb.device
                )
                action_ids_global = action_ids_t.clone()
                action_ids_global[:, 0] = wait2glob[action_ids_t[:, 0]]
            except Exception:
                action_ids_global = action_ids_t

            logits = model.pairwise_logits(op_emb, slot_emb, action_ids_global, valid_mask_t)

            # fallback NOOP αν κακοί logits
            if logits.numel() > 0 and torch.isfinite(logits).any().item():
                slot_feats_t = obs_dev.slot_feats.to(obs_dev.action_ids.device)
                slot_dist = slot_feats_t[obs_dev.action_ids[:, 1], 3].to(logits.device)
                lag_scale  = float(getattr(env, "lag_scale_min", 360.0))
                lambda_lag = float(getattr(env, "lambda_lag", 0.5))
                logits = logits - lambda_lag * (slot_dist / max(1.0, lag_scale))

            if logits.numel() == 0 or (not torch.isfinite(logits).any().item()):
                next_obs, r, done, info = env.noop_step(obs_cpu, penalty=getattr(env, "noop_penalty", -0.1))

                prev_window = curr_window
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
                    "data": data_cpu,
                    "slot2mach_idx": slot2mach_idx,
                    "slot_mids": slot_mids,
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

                last_next_obs = next_obs
                last_done = bool(done)

                if done:
                    episodes += 1
                    total_reward_sum += ep_reward
                    obs = env.reset(clear_hard=False, preserve_soft=True, keep_window=True)
                    break
                if total_steps >= target_steps:
                    return _finalize(transitions, total_steps, episodes, total_reward_sum, last_next_obs, model, obs_builder, env, device, window_tails)

                continue

            # ---- SOFT bias (bias-only) ----
            soft_map = getattr(env, "get_active_soft_fixes", lambda: {})()
            log_mean_beta = 0.0
            biased_candidates = torch.zeros(0, dtype=torch.bool, device=logits.device)
            if soft_map and (slot_mids is not None) and torch.isfinite(logits).all().item():
                action_ids_cpu = obs_cpu.action_ids
                A = int(action_ids_cpu.size(0))
                bias = torch.zeros(A, dtype=torch.float32, device=logits.device)
                for a in range(A):
                    oi, sj = action_ids_cpu[a].tolist()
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

            # ---- sample action ----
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
                "data": data_cpu,
                "slot2mach_idx": slot2mach_idx,
                "slot_mids": slot_mids,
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
            last_next_obs = next_obs
            last_done = bool(done)

           
            if done:
                episodes += 1
                total_reward_sum += ep_reward
                obs = env.reset(clear_hard=False, preserve_soft=True, keep_window=True)
                break
            if total_steps >= target_steps:
                return _finalize(transitions, total_steps, episodes, total_reward_sum, last_next_obs, model, obs_builder, env, device, window_tails)

       
    return _finalize(transitions, total_steps, episodes, total_reward_sum, last_next_obs, model, obs_builder, env, device, window_tails)


def _finalize(transitions, total_steps, episodes, total_reward_sum, last_next_obs, model, obs_builder, env, device, window_tails):
   
    if transitions:
        last_idx = len(transitions) - 1
        if not transitions[last_idx].get("done", False):
            boot = 0.0
            try:
                if last_next_obs is not None:
                    boot_obs_cpu = last_next_obs
                    boot_obs_dev = obs_to_device(boot_obs_cpu, device)
                    boot_data = obs_builder.build_heterodata(env.g, boot_obs_dev)
                    boot_data = hetero_to_device(boot_data, device)
                    h2, _, _, _ = model.encode(boot_data)
                    boot = float(model.value(h2).detach().cpu().item())
            except Exception:
                boot = 0.0
            transitions[last_idx]["bootstrap_value"] = boot
        else:
            transitions[last_idx]["bootstrap_value"] = 0.0

    stats = {
        "episodes": max(episodes, 1),
        "steps": total_steps,
        "avg_ep_reward": (total_reward_sum / max(1, episodes)) if episodes > 0 else 0.0,
    }
    return transitions, total_steps, stats, window_tails

