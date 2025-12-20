# FJSP_Spanish_Pilot/scripts/main.py
import os, faulthandler
faulthandler.enable()
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
 

import faulthandler
faulthandler.enable()

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathlib import Path
import argparse, subprocess, sys
import webbrowser


from datetime import datetime


from  data.factory_loader import FactoryLoader
from  data.request_source import RequestSource
from  graph.obs_builder import ObservationBuilder
from  environment.masks import MaskBuilder
from  rl.env_fjsp import FJSPEnv
from  rl.env_fjsp import SimpleRequestGenerator
from  models.actor_critic_fjsp import ActorCriticFJSP
from  rl.train_ppo import ppo_train
from  environment.services import ALL_SERVICES

from training.orchestrator import PeriodOrchestrator, DEFAULT_OUT_ROOT
from telemetry.periods import isoformat

from utils.stress_test_builder import stress_test_builder
from utils.config import load_config, cfg_get




PROJECT_ROOT = Path(__file__).resolve().parents[1]

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gantt", action="store_true", help="Launch Streamlit Gantt dashboard")
    
    ap.add_argument("--events-path", default=str("/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/logs/events.jsonl"),   # PROJECT_ROOT / "logs" / "events.jsonl" 
                    help="Path to events.jsonl")
    ap.add_argument("--gantt-port", type=int, default=8501, help="Streamlit port")
    return ap.parse_args()



def maybe_launch_gantt(args):
    if not args.start_gantt:
        return

    app_path = PROJECT_ROOT / "apps" / "gantt_app.py"
    events_path = Path(args.events_path).resolve()

    print(f"[GANTT] PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"[GANTT] app_path     = {app_path}  exists={app_path.exists()}")
    print(f"[GANTT] events_path  = {events_path}  exists={events_path.exists()}")

    if not app_path.exists():
        print("[GANTT][ERROR] Δεν βρίσκω το apps/gantt_app.py.")
        return

   
    events_path.parent.mkdir(parents=True, exist_ok=True)
    if not events_path.exists():
        events_path.touch()

  
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_log_path = logs_dir / f"streamlit_{stamp}.log"
    out_log = out_log_path.open("w")

    
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--", "--events", str(events_path),
        "--server.port", str(args.gantt_port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
        
        "--server.address", "0.0.0.0",
        
    ]

    print(f"[GANTT] launching: {' '.join(cmd)}  (cwd={PROJECT_ROOT})")
    print(f"[GANTT] tail -f {out_log_path}  # δες URL/σφάλματα")

    try:
        p = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),         
            stdout=out_log,
            stderr=subprocess.STDOUT,
        )
        print(f"[GANTT] PID={p.pid}")
       
        try:
            webbrowser.open(f"http://localhost:{args.gantt_port}")
        except Exception:
            pass
    except Exception as e:
        print(f"[GANTT][ERROR] Popen failed: {e}")

def main(args):
    
    # 1) Factory + Transitions 
    path_root = Path(__file__).resolve().parent
    factory_path = path_root / "synthetic_data/factory_transition.json"
    loader = FactoryLoader(factory_path, horizon_days=720, default_transition=0)
    g0, transition_matrix, t0 = loader.load()

    start_now = t0.hour*60 + t0.minute
    mask_builder = MaskBuilder()
    obs_builder  = ObservationBuilder(mask_builder)

    cfg = load_config(path_root / "utils/config.yaml")

    

    maybe_launch_gantt(args)
    
    # 2) Orchestrator 
    t0_iso = t0.isoformat()
    orchestrator = PeriodOrchestrator(
        events_path=args.events_path,
        t0_iso=t0_iso,
        out_root=DEFAULT_OUT_ROOT,          
        periods=["weekly", "monthly", "yearly"],
        checkpoint_tag="fjsp_ppo",
        auto_plot=True
    )

    # 3) Request generator
    req_gen = SimpleRequestGenerator(
        services_catalog=ALL_SERVICES,
        lam_per_hour=5.0,
        parts_range=(1, 150),
        multiplier_range=(0.7, 1.3),
        due_days_range=(2, 7),
        due_margin_days=2,
        customer_tt_range=(0, 60),
        rng_seed=42
    )

    env = FJSPEnv(
        g=g0,
        obs_builder=obs_builder,
        request_gen=req_gen,
        transition_matrix=transition_matrix,
        horizon_minutes=4*60,
        start_now=start_now,
        advance_policy="event",
        fixed_dt=1.0,
        verbose=True,
        
        log_jsonl_path=args.events_path
    )

    # 4) Model 
    wl, wu = env._current_window()
    if env.g is None:
        raise ValueError("env.g is None. Cannot build observation.")
    probe_obs = obs_builder.build(
        env.g, env.now,
        window=(wl, wu),
        fixed_constraints=env.fixed_constraints,
        transition_matrix=env.transition_matrix
    )
    hetero = obs_builder.build_heterodata(env.g, probe_obs)
    in_dims = {nt: hetero[nt].x.size(1) for nt in hetero.node_types}
    model = ActorCriticFJSP(in_dims, hidden_dim=128, gnn_out=64, heads=4, dropout=0.1, pair_d=128)

    
    # stress_test_builder(env, obs_builder, iters=200, do_hetero=True)


    # 5) Train PPO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ppo_train(
        env, model, obs_builder,
        device=device,
        horizon_days = 720,
        target_steps_per_update=56, #4096
        max_ep_len=256,#1024
        epochs=3,
        minibatch_size=32,
        gamma=0.99, gae_lambda=0.95,
        clip_eps=0.2, value_coef=0.5, entropy_coef=0.01,
        lr=3e-4,
        kl_threshold=None,
        save_assigned_path=str(Path("Requests_training") / "final_assignments.json"),
        on_update=orchestrator.on_update
    )

if __name__ == "__main__":
    args = parse_args()
    
    
    main(args)
