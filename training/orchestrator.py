# training/orchestrator.py
from __future__ import annotations
import os, json
from pathlib import Path
from datetime import datetime
from typing import Dict, List
from telemetry.aggregators import aggregate_events_by_period, dump_period_archives
from scripts.plot_metrics import plot_metrics_timeseries, plot_archival_per_key

DEFAULT_OUT_ROOT = "/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/out"

class PeriodOrchestrator:
    def __init__(
        self,
        *,
        events_path: str,
        t0_iso: str,
        out_root: str = DEFAULT_OUT_ROOT,           
        periods: List[str] = ("weekly","monthly","yearly"),
        checkpoint_tag: str = "fjsp_ppo",
        auto_plot: bool = True,                     
    ):
        self.events_path = str(events_path)
        self.t0_iso = str(t0_iso)
        self.periods = list(periods)
        self.auto_plot = bool(auto_plot)

        self.out_root = Path(out_root)
        self.aggregates_dir = self.out_root / "aggregates"
        self.checkpoints_dir = self.out_root / "checkpoints"
        self.plots_dir = self.out_root / "plots"

        self.aggregates_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        self.ckpt_tag = checkpoint_tag
        self._seen_keys: Dict[str, set] = {p: set() for p in self.periods}

    def _metrics_path(self, period: str) -> Path:
        return self.aggregates_dir / f"{period}_metrics.json"

    def _load_existing_metrics(self, period: str) -> dict:
        p = self._metrics_path(period)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_metrics(self, period: str, blob: dict):
        p = self._metrics_path(period)
        p.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")

    def _update_seen_from_metrics(self, period: str, blob: dict):
        self._seen_keys[period] |= set(blob.keys())

    def _new_keys(self, period: str, blob: dict) -> List[str]:
        return [k for k in blob.keys() if k not in self._seen_keys.get(period, set())]

    def _save_checkpoint(self, model, optimizer, period: str, keys: List[str], upd: int):
        if not keys: return
        last_key = sorted(keys)[-1]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.checkpoints_dir / f"{self.ckpt_tag}_{period}_{last_key}_upd{upd:04d}_{ts}.pt"
        try:
            import torch
            torch.save({
                "period": period, "period_key": last_key, "update": upd,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "timestamp": ts,
            }, path)
            print(f"[orchestrator] checkpoint saved: {path}")
        except Exception as e:
            print(f"[orchestrator][WARN] checkpoint failed: {e}")

    def on_update(self, *, upd: int, steps: int, rstats: dict, env, model, optimizer):
        new_any = False

        for p in self.periods:
            fresh = aggregate_events_by_period(self.events_path, p, self.t0_iso)
            merged = self._load_existing_metrics(p)
            merged.update(fresh)
            self._save_metrics(p, merged)

            new_keys = self._new_keys(p, fresh)
            if new_keys:
                new_any = True
                # archives per period key (CP input)
                dump_period_archives(self.events_path, str(self.aggregates_dir / "archives"), p, self.t0_iso)
                # checkpoint on new period
                self._save_checkpoint(model, optimizer, p, new_keys, upd)
            self._update_seen_from_metrics(p, merged)

        # index
        index = {
            "metrics": {p: str(self._metrics_path(p)) for p in self.periods},
            "archives_dir": str(self.aggregates_dir / "archives"),
            "plots_dir": str(self.plots_dir),
        }
        (self.aggregates_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

        # auto-plot
        if self.auto_plot and new_any:
            try:
                # latest rolling plots (overwrite)
                plot_metrics_timeseries(self.aggregates_dir, self.plots_dir, periods=tuple(self.periods), last=0)
                # archival plots per period key (no overwrite of prior keys)
                plot_archival_per_key(self.aggregates_dir, self.plots_dir, periods=tuple(self.periods))
                print(f"[orchestrator] plots updated under {self.plots_dir}")
            except Exception as e:
                print(f"[orchestrator][WARN] auto-plot failed: {e}")
