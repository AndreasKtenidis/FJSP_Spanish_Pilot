# FJSP_Spanish_Pilot/rl/train_fjsp_ppo.py
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam
import json, os

from FJSP_Spanish_Pilot.utils.export_schedule import graph_assignments_to_json
from FJSP_Spanish_Pilot.rl.buffer import RolloutBufferFJSP
from FJSP_Spanish_Pilot.rl.rollout_many import rollout_many


def ppo_train(
    env,                    # FJSPEnv
    model,                  # ActorCriticFJSP 
    obs_builder,            # ObservationBuilder
    *,
    device="cpu",
    updates=200,
    target_steps_per_update=32768,
    max_ep_len=2048,
    epochs=3,
    minibatch_size=1024,
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    lr=3e-4,
    kl_threshold=None,
    save_assigned_path: str | None = None,
    # Fixing head knobs
    fix_slot_coef: float = 0.05,     # BCE weight for (op,slot) head
    fix_mach_coef: float = 0.05,     # BCE weight for (op,machine) head
    fix_topk_slots: int = 2,         # how many (op,slot) to hard-fix at each window tail
    fix_topk_machs: int = 3          # how many (op,machine) to soft-fix at each window tail
):
    model.to(device)
    optimizer = Adam(model.parameters(), lr=lr)

    # helper: apply top-k fixes on a single ObsPack tail (last obs before window roll)
    def _apply_fixes_from_tail(tail_obs):
        """
        For a given tail ObsPack:
          - build HeteroData -> encode
          - compute fixing logits
          - pick top-k per head
          - call env.register_fix_* for the NEXT window (for_next_window=True)
        """
        with torch.no_grad():
            data = obs_builder.build_heterodata(env.g, tail_obs).to(device)
            h, op_emb, slot_emb, mach_emb = model.encode(data)

            action_ids = tail_obs.action_ids.to(device)
            valid_mask = tail_obs.valid_mask.to(device)
            A = int(action_ids.size(0))
            if A == 0 or (not valid_mask.any().item()):
                return

            # (1) (op,slot) hard-fix
            if fix_topk_slots > 0 and hasattr(model, "fixing_logits_masked"):
                try:
                    fix_logits = model.fixing_logits_masked(op_emb, slot_emb, action_ids, valid_mask)  # [A]
                    if fix_logits.numel() > 0 and torch.isfinite(fix_logits).any().item():
                        # mask to finite & valid
                        finite = torch.isfinite(fix_logits)
                        m = valid_mask & finite
                        if m.any():
                            # select top-k indices within mask
                            # we get global indices via masking with fill(-inf) trick
                            scores = torch.full_like(fix_logits, -torch.inf)
                            scores[m] = fix_logits[m]
                            k = min(fix_topk_slots, scores.numel())
                            topv, topi = torch.topk(scores, k)
                            # register unique (op,slot)
                            seen = set()
                            for a_idx, sc in zip(topi.tolist(), topv.tolist()):
                                if not torch.isfinite(torch.tensor(sc)):
                                    continue
                                oi, sj = action_ids[a_idx].tolist()
                                if oi < 0 or sj < 0:
                                    continue
                                op_id = tail_obs.op_ids[oi]
                                slot_id = tail_obs.slot_ids[sj]
                                key = (op_id, slot_id)
                                if key in seen:
                                    continue
                                seen.add(key)
                                # hard-fix for next window
                                env.register_fix_op2slot(op_id, slot_id, for_next_window=True)
                except Exception:
                    pass  # be robust if head is missing

            # (2) (op,machine) soft-fix
            if fix_topk_machs > 0 and hasattr(model, "fixing_mach_logits_masked"):
                try:
                    mach_logits = model.fixing_mach_logits_masked(op_emb, slot_emb, action_ids, valid_mask, mach_emb=mach_emb )
                    if mach_logits.numel() > 0 and torch.isfinite(mach_logits).any().item():
                        finite = torch.isfinite(mach_logits)
                        m2 = valid_mask & finite
                        if m2.any():
                            scores = torch.full_like(mach_logits, -torch.inf)
                            scores[m2] = mach_logits[m2]
                            k = min(fix_topk_machs, scores.numel())
                            topv, topi = torch.topk(scores, k)
                            # dedup per op (prefer highest score per op)
                            best_for_op = {}  # op_id -> (score, mach_id)
                            # precompute slot->machine
                            slot_mids = [env.g.slots[sid].machine_id for sid in tail_obs.slot_ids]
                            for a_idx, sc in zip(topi.tolist(), topv.tolist()):
                                if not torch.isfinite(torch.tensor(sc)):
                                    continue
                                oi, sj = action_ids[a_idx].tolist()
                                if oi < 0 or sj < 0:
                                    continue
                                op_id = tail_obs.op_ids[oi]
                                mach_id = slot_mids[sj]
                                prev = best_for_op.get(op_id)
                                if (prev is None) or (sc > prev[0]):
                                    best_for_op[op_id] = (sc, mach_id)
                            # register once per op
                            for op_id, (_sc, mach_id) in best_for_op.items():
                                env.register_fix_op2mach(op_id, mach_id, for_next_window=True)
                except Exception:
                    pass  # be robust if head is missing

    for upd in range(1, updates + 1):
        # 1) Rollout collection (+ window tails)
        transitions, steps, rstats, window_tails = rollout_many(
            env, model, obs_builder,
            target_steps=target_steps_per_update,
            max_ep_len=max_ep_len,
            device=device
        )
        buf = RolloutBufferFJSP()
        buf.extend(transitions)

        #  Apply fixes for the NEXT window(s) using window_tails
        # This prepares the environment so that when the horizon rolls,
        # the next window starts with constrained action space.
        if window_tails:
            for tail_obs in window_tails:
                _apply_fixes_from_tail(tail_obs)

        # 2) GAE / returns
        buf.finalize_gae(gamma=gamma, lam=gae_lambda, device=device)

        # Global advantage normalization (only non-noop)
        with torch.no_grad():
            idx_all = list(range(len(buf)))
            _, _, _, _, adv_all, _, is_noop_all = buf.tensors_for_indices(idx_all, device=device)
            mask = ~is_noop_all
            if mask.any():
                adv_mean = adv_all[mask].mean().item()
                adv_std  = adv_all[mask].std(unbiased=False).item()
                if adv_std < 1e-8:
                    adv_std = 1.0
            else:
                adv_mean, adv_std = 0.0, 1.0

        def norm_adv(x: torch.Tensor) -> torch.Tensor:
            return (x - adv_mean) / adv_std

        # ===== 3) PPO update =====
        model.train()
        last_kl = 0.0

        # auxiliary losses (averaged for logging)
        aux_slot_accum = 0.0
        aux_mach_accum = 0.0
        aux_cnt = 0
        bce = torch.nn.BCEWithLogitsLoss(reduction="none")

        for _ in range(epochs):
            for idxs in buf.iter_minibatches(minibatch_size, shuffle=True):
                actions, logp_old, values_old, returns, adv, obs_list, is_noop = buf.tensors_for_indices(idxs, device=device)
                adv = norm_adv(adv)

                new_logp_list, entropy_list, vpred_list = [], [], []
                slot_loss_terms, mach_loss_terms = [], []

                for k, obs in enumerate(obs_list):
                    data = obs_builder.build_heterodata(env.g, obs).to(device)
                    h, op_emb, slot_emb, mach_emb = model.encode(data)

                    # critic on all samples (noop included)
                    vpred_list.append(model.value(h).view(1))

                    if not is_noop[k]:
                        logits_t = model.pairwise_logits(
                            op_emb, slot_emb,
                            obs.action_ids.to(device),
                            obs.valid_mask.to(device)
                        )

                        if logits_t.numel() == 0 or (not torch.isfinite(logits_t).any().item()):
                            new_logp_list.append(torch.tensor(0.0, device=device))
                            entropy_list.append(torch.tensor(0.0, device=device))
                        else:
                            dist_t = Categorical(logits=logits_t)
                            new_logp_list.append(dist_t.log_prob(actions[k]))
                            entropy_list.append(dist_t.entropy().mean())

                            # ----- auxiliary BCE labels from on-policy chosen action -----
                            a_idx = int(actions[k].item())
                            action_ids_t = obs.action_ids.to(device)
                            valid_mask_t = obs.valid_mask.to(device)
                            A_k = int(action_ids_t.size(0))

                            if (fix_slot_coef > 0.0) and hasattr(model, "fixing_logits_masked") and A_k > 0:
                                try:
                                    fix_logits = model.fixing_logits_masked(op_emb, slot_emb, action_ids_t, valid_mask_t)
                                    if fix_logits.numel() > 0 and torch.isfinite(fix_logits).any().item():
                                        y = torch.zeros_like(fix_logits)
                                        if 0 <= a_idx < A_k:
                                            y[a_idx] = 1.0
                                        finite = torch.isfinite(fix_logits)
                                        m = valid_mask_t & finite
                                        if m.any():
                                            loss_slot = bce(fix_logits[m], y[m]).mean()
                                            slot_loss_terms.append(loss_slot)
                                except Exception:
                                    pass

                            if (fix_mach_coef > 0.0) and hasattr(model, "fixing_mach_logits_masked") and A_k > 0:
                                try:
                                    sel_i, sel_j = action_ids_t[a_idx].tolist()
                                    sel_sid = obs.slot_ids[sel_j]
                                    sel_mid = env.g.slots[sel_sid].machine_id
                                    # build per-action labels: 1 if same op and same machine as selected
                                    y_m = torch.zeros(A_k, dtype=torch.float32, device=device)
                                    slot_mids = [env.g.slots[sid].machine_id for sid in obs.slot_ids]
                                    for a_local in range(A_k):
                                        oi, sj = action_ids_t[a_local].tolist()
                                        if oi == sel_i and slot_mids[sj] == sel_mid:
                                            y_m[a_local] = 1.0

                                    fix_mach_logits = model.fixing_mach_logits_masked(
                                        op_emb, slot_emb, action_ids_t, valid_mask_t, mach_emb=mach_emb  # <—
                                    )
                                    if fix_mach_logits.numel() > 0 and torch.isfinite(fix_mach_logits).any().item():
                                        finite = torch.isfinite(fix_mach_logits)
                                        m2 = valid_mask_t & finite
                                        if m2.any():
                                            loss_mach = bce(fix_mach_logits[m2], y_m[m2]).mean()
                                            mach_loss_terms.append(loss_mach)
                                except Exception:
                                    pass
                    else:
                        new_logp_list.append(torch.tensor(0.0, device=device))
                        entropy_list.append(torch.tensor(0.0, device=device))

                new_logp = torch.stack(new_logp_list, dim=0)
                entropy  = torch.stack(entropy_list, dim=0)
                v_pred   = torch.cat(vpred_list, dim=0).squeeze(-1)

                # PPO policy loss (non-noop)
                non_noop = (~is_noop)
                if non_noop.any():
                    ratio = (new_logp[non_noop] - logp_old[non_noop]).exp()
                    surr1 = ratio * adv[non_noop]
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[non_noop]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    ent = entropy[non_noop].mean()
                    last_kl = (logp_old[non_noop] - new_logp[non_noop]).mean().abs().item()
                else:
                    policy_loss = torch.tensor(0.0, device=device)
                    ent = torch.tensor(0.0, device=device)
                    last_kl = 0.0

                # value loss with clipping (noop included)
                v_clipped = values_old + (v_pred - values_old).clamp(-clip_eps, clip_eps)
                v_loss1 = F.mse_loss(v_pred, returns, reduction="mean")
                v_loss2 = F.mse_loss(v_clipped, returns, reduction="mean")
                value_loss = torch.max(v_loss1, v_loss2)

                # auxiliary losses
                fix_slot_loss = torch.stack(slot_loss_terms).mean() if len(slot_loss_terms) else torch.tensor(0.0, device=device)
                fix_mach_loss = torch.stack(mach_loss_terms).mean() if len(mach_loss_terms) else torch.tensor(0.0, device=device)
                aux_slot_accum += float(fix_slot_loss.detach().cpu())
                aux_mach_accum += float(fix_mach_loss.detach().cpu())
                aux_cnt += 1

                # total loss
                loss = (
                    policy_loss
                    + value_coef * value_loss
                    - entropy_coef * ent
                    + fix_slot_coef * fix_slot_loss
                    + fix_mach_coef * fix_mach_loss
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

            # optional early stop on KL
            if kl_threshold is not None and last_kl > kl_threshold:
                break

        # save assignments (optional)
        if save_assigned_path is not None:
            payload = graph_assignments_to_json(env.g)
            os.makedirs(os.path.dirname(save_assigned_path), exist_ok=True)
            with open(save_assigned_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

        # stats
        arr = getattr(env, "stats_epoch", {}).get("arrivals", 0)
        asg = getattr(env, "stats_epoch", {}).get("assignments", 0)
        nps = getattr(env, "stats_epoch", {}).get("noops", 0)
        aux_slot_mean = (aux_slot_accum / max(1, aux_cnt)) if fix_slot_coef > 0.0 else 0.0
        aux_mach_mean = (aux_mach_accum / max(1, aux_cnt)) if fix_mach_coef > 0.0 else 0.0

        print(
            f"[upd {upd:04d}] steps={steps} | episodes≈{rstats['episodes']} | "
            f"avg_ep_R={rstats['avg_ep_reward']:.2f} | arrivals={arr} | "
            f"assigned={asg} | noops={nps} | fix_slot={aux_slot_mean:.4f} | fix_mach={aux_mach_mean:.4f}"
        )

        buf.clear()
