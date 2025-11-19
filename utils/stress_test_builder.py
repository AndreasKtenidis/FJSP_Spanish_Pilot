import torch

def stress_test_builder(env, obs_builder, iters=200, do_hetero=False):
    import gc, time
    print(f"[stress] builder x{iters} ...")
    t0 = time.time()
    for k in range(iters):
        wl, wu = env._current_window()
        obs = obs_builder.build(env.g, env.now, window=(wl, wu), fixed_constraints=env.fixed_constraints)

        # βασικές συνέπειες σχήματος
        assert obs.action_ids.ndim == 2 and obs.action_ids.size(1) == 2
        assert obs.valid_mask.ndim == 1 and obs.valid_mask.size(0) == obs.action_ids.size(0)
        assert obs.op_feats.ndim == 2 and obs.slot_feats.ndim == 2

        # προαιρετικά έλεγξε heterodata & edges
        if do_hetero:
            data = obs_builder.build_heterodata(env.g, obs)
            # ελαφριά sanity
            for et in data.edge_types:
                ei = data[et].edge_index
                assert ei.dtype == torch.long and ei.ndim == 2 and ei.size(0) == 2

        # force CPU tensors να μείνουν CPU (ο builder είναι CPU-only)
        for t in (obs.op_feats, obs.slot_feats, obs.action_ids, obs.valid_mask):
            assert t.device.type == "cpu"

        # “χρησιμοποίησε” τα tensors για να μην κάνει DCE ο interpreter
        _ = (obs.op_feats.size(0) + obs.slot_feats.size(0) + obs.action_ids.size(0) + obs.valid_mask.size(0))

        if (k+1) % 25 == 0:
            print(f"  {k+1}/{iters} ok")

        # καθάρισμα
        del obs
        if do_hetero: del data
        gc.collect()

    dt = time.time() - t0
    print(f"[stress] OK in {dt:.2f}s")


