import os
import sys
import time
import copy
import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_processing16 import (
    load_and_preprocess_data,
    split_data_by_month,
    PVDataset,
    USED_HOURS,
    HOURS_PER_DAY,
)
from metrics_utils import calculate_metrics

# =============================================================================
# [2026 temporal test] SELF-CONTAINED ADDITIONS (timing, resources, log, 2026 test,
# one CSV + one TXT output). Nothing below changes the modelling method:
# preprocessing/QC rules, 80/10/10 monthly split, grid search, model selection,
# seed 42 and final training are those of the validated campaign.
# * The pipeline receives ONLY the rows before CUTOFF_DATE (2026-01-01).
# * The rows from CUTOFF_DATE on are pre-processed separately with the same QC
#   rules (same load_and_preprocess_data) and used ONLY as an external test of the
#   already selected final model (never for grid search / selection).
# * Output: ONE CSV + ONE TXT, saved next to the script and named after it
#   (e.g. lstm_16h.csv / lstm_16h.txt).
# Optional packages for resource monitoring:  pip install psutil nvidia-ml-py
# =============================================================================

import datetime as _dt
import inspect
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# ---------------------------------------------------------------------------
# Configuration of this run
# ---------------------------------------------------------------------------
SEED = 42                                  # same seed as the validated campaign
CUTOFF_DATE = "2026-01-01"                 # < cutoff: development data, >= cutoff: external test
RESOURCE_SAMPLING_INTERVAL_S = 1.0         # resource sampling period during training
MIN_RELIABLE_CPU_WALL_S = 0.2              # shorter trainings: CPU % not reported (timer resolution)
SAVE_MODELS = False                        # True: also save final model weights + scalers (extra files)
TARGET = "power_cittadella"
DAYTIME_HOURS_16H = list(range(5, 21))     # 05:00-20:00 UTC (16-hour variants)

RUN = None          # the active Run object (created by run_main)


# ---------------------------------------------------------------------------
# Script identification (canonical names, independent of label typos)
# ---------------------------------------------------------------------------
_MODEL_PATTERNS = [
    (r"^ridge", "Ridge", "ML"),
    (r"^random_forest", "RandomForest", "ML"),
    (r"^linear_regression", "LinearRegression", "ML"),
    (r"^lasso", "Lasso", "ML"),
    (r"^lightgbm", "LightGBM", "ML"),
    (r"^xgboost", "XGBoost", "ML"),
    (r"^svr", "SVR", "ML"),
    (r"^autoformer", "Autoformer", "DL"),
    (r"^gru", "GRU", "DL"),
    (r"^lstm", "LSTM", "DL"),
    (r"^mamba", "Mamba", "DL"),
    (r"^min_?gru", "MinGRU", "DL"),
    (r"^min_?lstm", "MinLSTM", "DL"),
    (r"^patchtst", "PatchTST", "DL"),
    (r"^timesnet", "TimesNet", "DL"),
    (r"^transformer", "Transformer", "DL"),
    (r"^temporal_cnn", "TemporalCNN", "DL"),
]


def identify_script(stem):
    low = stem.lower()
    model, family = stem, "?"
    for pattern, name, fam in _MODEL_PATTERNS:
        if re.match(pattern, low):
            model, family = name, fam
            break
    if "16h" in low or "16hour" in low:
        variant = "16h"
    elif "historical" in low:
        variant = "historical_irradiance"
    elif re.search(r"(^|_)mae(_|\(|$)", low):
        variant = "24h_MAE_selection"
    else:
        variant = "24h"
    selection = "MAE" if variant == "24h_MAE_selection" else "RMSE"
    return model, family, variant, selection


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _now():
    return _dt.datetime.now().astimezone()


def _iso(t):
    return t.isoformat(timespec="seconds") if t is not None else None


def _to_float(v):
    try:
        if v is None:
            return None
        arr = np.asarray(v)
        if arr.size != 1:
            return None
        return float(arr.reshape(-1)[0])
    except Exception:
        return None


def _clean_metrics(metrics):
    out = {}
    for k, v in (metrics or {}).items():
        fv = _to_float(v)
        if fv is not None:
            out[str(k)] = fv
    return out


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _int_like_columns(df):
    """Write integer-valued columns (Seed, Epochs, day counts, ...) as integers, not 42.0."""
    df = df.copy()
    for c in df.columns:
        col = df[c]
        if col.dtype.kind == "f":
            vals = col.dropna()
            if len(vals) and np.all(np.isfinite(vals)) and np.all(vals == np.round(vals)) \
                    and c in _INTEGER_COLUMNS:
                df[c] = col.astype("Int64")
        elif col.dtype == object and c in _INTEGER_COLUMNS:
            df[c] = col.map(lambda v: int(v) if isinstance(v, float) and np.isfinite(v) and v == round(v) else v)
    return df


_INTEGER_COLUMNS = {"Seed", "Epochs", "Epochs_Run", "Max_Epochs", "Early_Stopping_Epoch", "Early_Stopping_Patience",
                    "Best_Epoch", "N_Train_Days", "N_Validation_Days", "N_Test10_Days", "N_Test2026_Days",
                    "Grid_N_Experiments", "CPU_Logical_Cores", "Resource_Samples", "hour"}


def _atomic_to_csv(df, path):
    df = _int_like_columns(df)
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _torch():
    try:
        import torch  # noqa
        return torch
    except Exception:
        return None


def _is_cuda(device):
    if device is None:
        return False
    return "cuda" in str(device)


# ---------------------------------------------------------------------------
# Training-loop notes (filled by the patched train_and_validate functions)
# ---------------------------------------------------------------------------
_LAST_TRAIN_INFO = {}


def note_training(epochs_run, max_epochs, early_stopped, best_epoch, best_val_loss, patience=None):
    """Called at the end of every train_and_validate()."""
    _LAST_TRAIN_INFO.clear()
    _LAST_TRAIN_INFO.update({
        "Epochs_Run": int(epochs_run),
        "Max_Epochs": int(max_epochs),
        "Early_Stopping_Triggered": bool(early_stopped),
        "Early_Stopping_Epoch": int(epochs_run) if early_stopped else None,
        "Best_Epoch": int(best_epoch) if best_epoch is not None else None,
        "Best_Validation_Loss": _to_float(best_val_loss),
        "Early_Stopping_Patience": int(patience) if patience is not None else None,
    })


def _pop_train_info():
    info = dict(_LAST_TRAIN_INFO)
    _LAST_TRAIN_INFO.clear()
    return info


# ---------------------------------------------------------------------------
# GPU probe (NVML -> nvidia-smi -> none)
# ---------------------------------------------------------------------------
class _GpuProbe:
    def __init__(self, device):
        self.mode = None
        self.name = None
        self.index = 0
        self.notes = []
        torch = _torch()
        try:
            if torch is not None and _is_cuda(device):
                idx = torch.device(device).index
                logical = idx if idx is not None else torch.cuda.current_device()
                visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                if visible:
                    ids = [v.strip() for v in visible.split(",") if v.strip()]
                    self.index = int(ids[logical]) if logical < len(ids) and ids[logical].isdigit() else logical
                else:
                    self.index = logical
                self.name = torch.cuda.get_device_name(logical)
        except Exception as exc:
            self.notes.append(f"gpu index: {exc}")
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            self.mode = "nvml"
            if self.name is None:
                n = pynvml.nvmlDeviceGetName(self._handle)
                self.name = n.decode() if isinstance(n, bytes) else n
        except Exception:
            if shutil.which("nvidia-smi"):
                self.mode = "nvidia-smi"
            else:
                self.notes.append("GPU utilisation not available (install nvidia-ml-py)")

    def read(self):
        """Return (gpu_util_percent, device_mem_used_MB, process_mem_used_MB)."""
        try:
            if self.mode == "nvml":
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20
                proc_mem = None
                try:
                    pid = os.getpid()
                    for p in self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle):
                        if p.pid == pid and p.usedGpuMemory is not None:
                            proc_mem = p.usedGpuMemory / 2**20
                except Exception:
                    pass
                return float(util), float(mem), proc_mem
            if self.mode == "nvidia-smi":
                out = subprocess.run(
                    ["nvidia-smi", f"--id={self.index}",
                     "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()
                if out:
                    u, m = [float(x) for x in out[0].split(",")[:2]]
                    return u, m, None
        except Exception:
            pass
        return None, None, None


# ---------------------------------------------------------------------------
# Resource monitor
# ---------------------------------------------------------------------------
class ResourceMonitor:
    """Samples CPU, RAM, GPU and VRAM of this process (and its child processes)."""

    def __init__(self, device=None, interval=RESOURCE_SAMPLING_INTERVAL_S):
        self.device = device
        self.interval = float(interval)
        self.samples = []
        self.notes = []
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.use_gpu = _is_cuda(device)
        self.gpu = _GpuProbe(device) if self.use_gpu else None

    # -- CPU bookkeeping -------------------------------------------------
    def _proc_cpu(self, p):
        t = p.cpu_times()
        return float(t.user + t.system)

    def _children(self):
        try:
            return self.proc.children(recursive=True)
        except Exception:
            return []

    def _sample(self):
        rec = {"t": time.perf_counter()}
        if psutil is not None:
            try:
                rec["cpu"] = self.proc.cpu_percent(None)
                rss = self.proc.memory_info().rss
                for c in self._children():
                    try:
                        if c.pid not in self._child_seen:
                            c.cpu_percent(None)
                            self._child_seen.add(c.pid)
                            self._child_cpu_start.setdefault(c.pid, self._proc_cpu(c))
                        rec["cpu"] += c.cpu_percent(None)
                        rss += c.memory_info().rss
                        self._child_cpu_last[c.pid] = self._proc_cpu(c)
                    except Exception:
                        pass
                rec["rss_mb"] = rss / 2**20
                rec["sys_ram_used_mb"] = psutil.virtual_memory().used / 2**20
            except Exception as exc:
                self.notes.append(f"psutil sample: {exc}")
        if self.gpu is not None:
            util, mem, pmem = self.gpu.read()
            rec["gpu_util"] = util
            rec["vram_dev_mb"] = mem
            rec["vram_proc_mb"] = pmem
        with self._lock:
            self.samples.append(rec)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        self.t0 = time.perf_counter()
        torch = _torch()
        if self.use_gpu and torch is not None:
            try:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            except Exception as exc:
                self.notes.append(f"torch peak reset: {exc}")
        if psutil is not None:
            self.proc = psutil.Process()
            self.cpu0 = self._proc_cpu(self.proc)
            self.proc.cpu_percent(None)
            self._child_seen = set()
            self._child_cpu_start = {}
            self._child_cpu_last = {}
            for c in self._children():
                try:
                    c.cpu_percent(None)
                    self._child_seen.add(c.pid)
                    v = self._proc_cpu(c)
                    self._child_cpu_start[c.pid] = v
                    self._child_cpu_last[c.pid] = v
                except Exception:
                    pass
        else:
            self.notes.append("psutil not installed: CPU/RAM not measured (pip install psutil)")
        self._initial = {}
        if psutil is not None:
            try:
                self._initial["rss_mb"] = self.proc.memory_info().rss / 2**20
            except Exception:
                pass
        if self.gpu is not None:
            u, m, p = self.gpu.read()
            self._initial.update({"gpu_util": u, "vram_dev_mb": m, "vram_proc_mb": p})
        self._thread = threading.Thread(target=self._loop, name="resource-monitor", daemon=True)
        self._thread.start()

    def stop(self):
        torch = _torch()
        if self.use_gpu and torch is not None:
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        wall = time.perf_counter() - self.t0
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._sample()                         # final sample at the end of training
        res = {"Resource_Samples": len(self.samples)}
        n_cores = psutil.cpu_count(logical=True) if psutil is not None else os.cpu_count()
        res["CPU_Logical_Cores"] = n_cores
        if psutil is not None:
            cpu_s = self._proc_cpu(self.proc) - self.cpu0
            for pid, last in self._child_cpu_last.items():
                cpu_s += max(0.0, last - self._child_cpu_start.get(pid, last))
            cpu_avg = 100.0 * cpu_s / wall if wall > 0 else None
            timed = [s["cpu"] for s in self.samples[:-1] if "cpu" in s]
            cpu_max = max(timed) if timed else cpu_avg
            if cpu_max is not None and cpu_avg is not None:
                cpu_max = max(cpu_max, cpu_avg)
            if wall < MIN_RELIABLE_CPU_WALL_S:
                cpu_avg = cpu_max = None
                self.notes.append(
                    f"training lasted {wall:.3f}s: too short for a reliable CPU-utilisation "
                    f"measurement (CPU clock resolution ~10 ms), CPU left empty")
            rss = [s["rss_mb"] for s in self.samples if "rss_mb" in s]
            if "rss_mb" in self._initial:
                rss.append(self._initial["rss_mb"])
            sys_ram = [s["sys_ram_used_mb"] for s in self.samples if "sys_ram_used_mb" in s]
            res.update({
                "CPU_Time_s": cpu_s,
                "CPU_avg_pct_of_1core": cpu_avg,
                "CPU_max_pct_of_1core": cpu_max,
                "CPU_avg_pct_of_machine": cpu_avg / n_cores if cpu_avg is not None and n_cores else None,
                "CPU_max_pct_of_machine": cpu_max / n_cores if cpu_max is not None and n_cores else None,
                "RAM_process_avg_MB": float(np.mean(rss)) if rss else None,
                "RAM_process_max_MB": float(np.max(rss)) if rss else None,
                "RAM_system_used_max_MB": float(np.max(sys_ram)) if sys_ram else None,
            })
        if self.gpu is not None:
            gu = [s["gpu_util"] for s in self.samples if s.get("gpu_util") is not None]
            vd = [s["vram_dev_mb"] for s in self.samples if s.get("vram_dev_mb") is not None]
            vp = [s["vram_proc_mb"] for s in self.samples if s.get("vram_proc_mb") is not None]
            res.update({
                "GPU_Name": self.gpu.name,
                "GPU_Probe": self.gpu.mode,
                "GPU_util_avg_pct": float(np.mean(gu)) if gu else None,
                "GPU_util_max_pct": float(np.max(gu)) if gu else None,
                "VRAM_device_used_max_MB": float(np.max(vd)) if vd else None,
                "VRAM_process_max_MB": float(np.max(vp)) if vp else None,
            })
            if torch is not None:
                try:
                    res["Torch_max_allocated_MB"] = torch.cuda.max_memory_allocated(self.device) / 2**20
                    res["Torch_max_reserved_MB"] = torch.cuda.max_memory_reserved(self.device) / 2**20
                except Exception as exc:
                    self.notes.append(f"torch memory: {exc}")
            self.notes.extend(self.gpu.notes)
        else:
            res["GPU_Name"] = "not used (CPU)"
        if len(self.samples) <= 1 and wall >= MIN_RELIABLE_CPU_WALL_S:
            self.notes.append(
                "training shorter than the sampling interval: CPU average is exact "
                "(CPU-time / wall-time), peak values are from start/end samples only"
            )
        res["Resource_Notes"] = "; ".join(dict.fromkeys(self.notes)) or None
        return res


class TrainingPhase:
    """Context manager: wall-clock time + date/time + resources of a training call."""

    def __init__(self, run, device=None, label="final_training"):
        self.run = run
        self.device = device
        self.label = label
        self.result = {}

    def __enter__(self):
        _pop_train_info()
        self.monitor = ResourceMonitor(self.device)
        self.start_dt = _now()
        self.monitor.start()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        torch = _torch()
        if _is_cuda(self.device) and torch is not None:
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        seconds = time.perf_counter() - self.t0
        end_dt = _now()
        res = self.monitor.stop()
        self.result = {
            "Training_Start": _iso(self.start_dt),
            "Training_End": _iso(end_dt),
            "Training_Time_s": seconds,
            "Training_Time_min": seconds / 60.0,
            "Device": str(self.device) if self.device is not None else "cpu",
        }
        self.result.update(_pop_train_info())
        self.result.update(res)
        if exc_type is not None:
            self.result["Training_Error"] = f"{exc_type.__name__}: {exc}"
        return False

    @property
    def seconds(self):
        return self.result.get("Training_Time_s", float("nan"))


# ---------------------------------------------------------------------------
# The run object
# ---------------------------------------------------------------------------
class Run:
    def __init__(self, script_file, module_globals=None):
        self.script_path = Path(script_file).resolve()
        self.stem = self.script_path.stem
        self.base_dir = self.script_path.parent
        self.root = self.base_dir                 # outputs are saved next to the script (no extra folder)
        out_stem = self.stem                      # output files are named after the script (model name)
        self.csv_path = self.root / f"{out_stem}.csv"
        self.txt_path = self.root / f"{out_stem}.txt"
        self.dirs = {"models": self.root / "saved_models"}
        self.globals = module_globals or {}
        self.model, self.family, self.variant, self.selection_metric = identify_script(self.stem)
        self.original_label = (self.globals.get("MODEL_DISPLAY_NAME")
                               or self.globals.get("MODEL_LABEL")
                               or self.model)
        self.is_16h = self.variant == "16h"
        self.eval_hours = DAYTIME_HOURS_16H if self.is_16h else list(range(24))
        self.df_2026 = None
        self.test_df = None
        self.split_counts = {}
        self.data_load_time = None
        self.records = []
        self.cur = None
        self.status = "RUNNING"
        self.errors = []
        self.warning_count = 0
        self.start_dt = _now()
        self.t_script0 = time.perf_counter()
        self._setup_logging()
        self._log_header()

    # -- logging ---------------------------------------------------------
    def _setup_logging(self):
        self.log_lines = []                       # the log is written inside the TXT output
        self.logger = logging.getLogger(f"temporal2026.{self.stem}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        for h in list(self.logger.handlers):
            self.logger.removeHandler(h)
        run_lines = self.log_lines

        class _ListHandler(logging.Handler):
            def emit(self, record):
                run_lines.append(self.format(record))

        fh = _ListHandler()
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        self.logger.addHandler(fh)
        original_showwarning = warnings.showwarning
        run = self

        def _showwarning(message, category, filename, lineno, file=None, line=None):
            run.warning_count += 1
            scen = run.cur["Scenario"] if run.cur else "-"
            run.logger.warning(f"[{scen}] {category.__name__}: {message} ({Path(filename).name}:{lineno})")
            original_showwarning(message, category, filename, lineno, file, line)

        warnings.showwarning = _showwarning

    def log(self, msg, level=logging.INFO):
        self.logger.log(level, msg)

    def _log_header(self):
        torch = _torch()
        lines = [
            "=" * 78,
            "2026 TEMPORAL TEST RUN (separate from the validated campaign)",
            f"Script            : {self.script_path.name}",
            f"Model / variant   : {self.model} / {self.variant}   (label in script: {self.original_label})",
            f"Selection metric  : {self.selection_metric} on validation (unchanged)",
            f"Seed              : {SEED}",
            f"Data cutoff       : development data < {CUTOFF_DATE}; external test >= {CUTOFF_DATE}",
            f"Start             : {_iso(self.start_dt)}",
            f"Host / OS         : {platform.node()} / {platform.platform()}",
            f"Python            : {sys.version.split()[0]}",
            f"numpy / pandas    : {np.__version__} / {pd.__version__}",
        ]
        try:
            import sklearn
            lines.append(f"scikit-learn      : {sklearn.__version__}")
        except Exception:
            pass
        if torch is not None and self.family == "DL":
            cuda = torch.cuda.is_available()
            lines.append(f"torch             : {torch.__version__} (CUDA available: {cuda})")
            if cuda:
                lines.append(f"GPU               : {torch.cuda.get_device_name(0)}")
        if psutil is not None:
            lines.append(f"CPU cores (logical): {psutil.cpu_count(logical=True)}; "
                         f"RAM total: {psutil.virtual_memory().total / 2**30:.1f} GB")
        else:
            lines.append("psutil NOT installed -> CPU/RAM monitoring disabled (pip install psutil)")
        lines.append("=" * 78)
        for line in lines:
            self.log(line)

    # -- data --------------------------------------------------------------
    def load_data(self, load_fn, input_path, *args, **kwargs):
        """Return ONLY the pre-2026 data; the 2026 data are kept in self.df_2026.

        The unchanged load_and_preprocess_data() is called twice. Each call sees
        only the raw Excel rows of one period (the rows are selected on date_UTC
        right after reading, i.e. before any quality-control step), so each period
        is pre-processed on its own with exactly the same rules.
        """
        t0 = time.perf_counter()
        original_read_excel = pd.read_excel
        full = original_read_excel(input_path)
        date_col = next(c for c in full.columns if str(c).strip() == "date_UTC")
        stamps = pd.to_datetime(full[date_col])
        cutoff = pd.Timestamp(CUTOFF_DATE)

        def _reader(mask):
            return lambda *a, **k: full.loc[mask].reset_index(drop=True).copy()

        try:
            pd.read_excel = _reader(stamps < cutoff)
            df_dev = load_fn(input_path, *args, **kwargs)
            pd.read_excel = _reader(stamps >= cutoff)
            df_26 = load_fn(input_path, *args, **kwargs)
        finally:
            pd.read_excel = original_read_excel
        self.data_load_time = time.perf_counter() - t0
        if len(df_dev) and pd.to_datetime(df_dev["date_UTC"]).max() >= cutoff:
            raise RuntimeError("Development data contain timestamps after the cutoff.")
        if len(df_26) and pd.to_datetime(df_26["date_UTC"]).min() < cutoff:
            raise RuntimeError("2026 test data contain timestamps before the cutoff.")
        self.df_2026 = df_26
        self.dev_dates = (str(df_dev["date"].min()), str(df_dev["date"].max()), int(df_dev["date"].nunique()))
        days26 = self._complete_days(df_26)
        self.test2026_days = days26
        self.log(f"Data loaded in {self.data_load_time:.2f}s | development: {self.dev_dates[2]} days "
                 f"({self.dev_dates[0]} .. {self.dev_dates[1]}) | 2026 external test: {len(days26)} complete days")
        if days26:
            months = pd.Series(pd.to_datetime(days26)).dt.strftime("%Y-%m").value_counts().sort_index()
            self.log("2026 test days per month: " + ", ".join(f"{m}: {n}" for m, n in months.items()))
            self.log("2026 test dates: " + ", ".join(str(d) for d in days26))
        else:
            self.log("No complete 2026 day is available: the 2026 test will be skipped.", logging.WARNING)
        return df_dev

    def _complete_days(self, df):
        if df is None or not len(df):
            return []
        sub = df[df["hour"].isin(self.eval_hours)]
        counts = sub.groupby("date").size()
        return sorted(counts[counts == len(self.eval_hours)].index)

    @property
    def has_2026(self):
        return bool(getattr(self, "test2026_days", []))

    def set_splits(self, train_df, val_df, test_df):
        self.test_df = test_df
        self.split_counts = {
            "N_Train_Days": int(train_df["date"].nunique()),
            "N_Validation_Days": int(val_df["date"].nunique()),
            "N_Test10_Days": int(test_df["date"].nunique()),
            "N_Test2026_Days": len(getattr(self, "test2026_days", [])),
        }
        self.log("Split (unchanged method, pre-2026 data only): "
                 + ", ".join(f"{k}={v}" for k, v in self.split_counts.items()))

    # -- per-scenario bookkeeping -----------------------------------------
    def begin_scenario(self, scenario):
        self.cur = {"Scenario": scenario, "_t0": time.perf_counter(), "Data_Prep_Time_s": 0.0}
        self.log("-" * 78)
        self.log(f"Scenario {scenario}: started")

    def note_grid(self, total_seconds, n_experiments):
        if self.cur is None:
            return
        self.cur["Grid_Total_Time_s"] = float(total_seconds)
        self.cur["Grid_N_Experiments"] = int(n_experiments)
        self.log(f"Scenario {self.cur['Scenario']}: grid search finished, {n_experiments} experiments "
                 f"in {total_seconds:.1f}s")

    def note_data_prep(self, seconds):
        if self.cur is not None:
            self.cur["Data_Prep_Time_s"] = self.cur.get("Data_Prep_Time_s", 0.0) + float(seconds)

    def training_phase(self, device=None):
        return TrainingPhase(self, device=device)

    def store_final(self, model=None, scalers=None, training=None, test10_time=None,
                    test2026_metrics=None, test2026_pred=None, test2026_true=None,
                    test2026_time=None, final_training_data="train",
                    training_source="final retraining from scratch with the selected hyperparameters"):
        if self.cur is None:
            return
        tr = dict(training.result) if training is not None else {}
        self.cur.update(tr)
        self.cur["Final_Training_Data"] = final_training_data
        self.cur["Training_Source"] = training_source
        self.cur["Test10_Prediction_Time_s"] = _to_float(test10_time)
        self.cur["Test2026_Prediction_Time_s"] = _to_float(test2026_time)
        self.cur["_test2026_metrics"] = _clean_metrics(test2026_metrics)
        self.cur["_test2026_pred"] = None if test2026_pred is None else np.asarray(test2026_pred, float).reshape(-1)
        self.cur["_test2026_true"] = None if test2026_true is None else np.asarray(test2026_true, float).reshape(-1)
        if SAVE_MODELS and model is not None:
            self.dirs["models"].mkdir(exist_ok=True)
            self.cur["Model_File"] = self._save_model(model, scalers)

    def _save_model(self, model, scalers):
        scen = self.cur["Scenario"]
        try:
            import joblib
            torch = _torch()
            if torch is not None and isinstance(model, torch.nn.Module):
                path = self.dirs["models"] / f"{self.stem}__{scen}.pt"
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(state, path)
                if scalers is not None:
                    joblib.dump({"scaler_X": scalers[0], "scaler_y": scalers[1]},
                                self.dirs["models"] / f"{self.stem}__{scen}__scalers.joblib")
            else:
                path = self.dirs["models"] / f"{self.stem}__{scen}.joblib"
                payload = {"model": model}
                if scalers is not None:
                    payload.update({"scaler_X": scalers[0], "scaler_y": scalers[1]})
                joblib.dump(payload, path, compress=3)
            return str(path.relative_to(self.root))
        except Exception as exc:
            self.log(f"Scenario {scen}: model could not be saved: {exc}", logging.WARNING)
            return None

    def record(self, requested_features, training_features, hyperparameters, validation_metrics,
               test10_metrics, avg_grid_time=None, test10_true=None, test10_pred=None,
               test10_frame=None, best_epochs_grid=None, best_val_loss_grid=None):
        if self.cur is None:
            raise RuntimeError("record() called outside a scenario")
        cur = self.cur
        scen = cur["Scenario"]
        hp = hyperparameters
        if isinstance(hp, str):
            try:
                hp = json.loads(hp)
            except Exception:
                hp = {"raw": hp}
        hp = _jsonable(dict(hp or {}))
        row = {
            "Script": self.script_path.name,
            "Model": self.model,
            "Variant": self.variant,
            "Family": self.family,
            "Model_Label_In_Script": self.original_label,
            "Scenario": scen,
            "Requested_Features": json.dumps(list(requested_features)),
            "Training_Features": json.dumps(list(training_features or requested_features)),
            "Seed": SEED,
            "Data_Cutoff": CUTOFF_DATE,
            "Selection_Metric": self.selection_metric,
            **self.split_counts,
            "Test2026_Dates": ";".join(str(d) for d in getattr(self, "test2026_days", [])),
            "Best_Hyperparameters": json.dumps(hp, sort_keys=True),
        }
        for k, v in hp.items():
            row[f"Hyperparameter_{k}"] = v
        row["Grid_N_Experiments"] = cur.get("Grid_N_Experiments")
        row["Grid_Avg_Time_Per_Experiment_s"] = _to_float(avg_grid_time)
        row["Grid_Total_Time_s"] = cur.get("Grid_Total_Time_s")
        row["Data_Load_Time_s"] = self.data_load_time
        row["Data_Prep_Time_s"] = cur.get("Data_Prep_Time_s")
        for key in ("Final_Training_Data", "Training_Source", "Device", "Training_Start", "Training_End",
                    "Training_Time_s", "Training_Time_min", "Epochs_Run", "Max_Epochs",
                    "Early_Stopping_Triggered", "Early_Stopping_Epoch", "Early_Stopping_Patience",
                    "Best_Epoch", "Best_Validation_Loss"):
            row[key] = cur.get(key)
        if row["Best_Validation_Loss"] is None and best_val_loss_grid is not None:
            row["Best_Validation_Loss"] = _to_float(best_val_loss_grid)
        if self.family == "ML":
            row["Epochs_Run"] = "not_applicable"            # ML models have no epochs
            row["Early_Stopping_Triggered"] = "not_applicable"
        row["Test10_Prediction_Time_s"] = cur.get("Test10_Prediction_Time_s")
        row["Test2026_Prediction_Time_s"] = cur.get("Test2026_Prediction_Time_s")
        tr = cur.get("Training_Time_s")
        t10 = cur.get("Test10_Prediction_Time_s")
        row["Final_Train_Plus_Test10_Time_s"] = (tr + t10) if (tr is not None and t10 is not None) else None
        for key in ("CPU_Logical_Cores", "CPU_Time_s", "CPU_avg_pct_of_1core", "CPU_max_pct_of_1core",
                    "CPU_avg_pct_of_machine", "CPU_max_pct_of_machine", "RAM_process_avg_MB",
                    "RAM_process_max_MB", "RAM_system_used_max_MB", "GPU_Name", "GPU_Probe",
                    "GPU_util_avg_pct", "GPU_util_max_pct", "VRAM_device_used_max_MB",
                    "VRAM_process_max_MB", "Torch_max_allocated_MB", "Torch_max_reserved_MB",
                    "Resource_Samples", "Resource_Notes", "Training_Error"):
            row[key] = cur.get(key)
        for k, v in _clean_metrics(validation_metrics).items():
            row[f"Validation_{k}"] = v
        for k, v in _clean_metrics(test10_metrics).items():
            row[f"Test10_{k}"] = v
        for k, v in cur.get("_test2026_metrics", {}).items():
            row[f"Test2026_{k}"] = v
        row["Model_File"] = cur.get("Model_File")
        row["Scenario_Wall_Time_s"] = time.perf_counter() - cur["_t0"]
        row["Status"] = "OK"
        row = self._core_columns_first(row)

        # prediction tables (aligned by date/hour, verified against the data)
        self._add_predictions("test10", scen, self.test_df, test10_true, test10_pred, test10_frame)
        if self.has_2026 and cur.get("_test2026_pred") is not None:
            self._add_predictions("test2026", scen, self.df_2026, cur["_test2026_true"], cur["_test2026_pred"], None)

        self.records.append(row)
        self._log_scenario(row)
        self.cur = None
        return row

    @staticmethod
    def _gb(mb):
        return None if mb is None else float(mb) / 1024.0

    def _core_columns_first(self, row):
        """Requested summary columns first, then test-10% and test-2026 errors, then details."""
        vram = row.get("VRAM_process_max_MB")
        if vram is None:
            vram = row.get("Torch_max_reserved_MB")
        core = {
            "Model": row["Model"],
            "Variant": row["Variant"],
            "Scenario": row["Scenario"],
            "Seed": row["Seed"],
            "Training_Start": row.get("Training_Start"),
            "Training_End": row.get("Training_End"),
            "Training_Time_s": row.get("Training_Time_s"),
            "Epochs": row.get("Epochs_Run"),
            "CPU_mean_percent": row.get("CPU_avg_pct_of_1core"),
            "CPU_max_percent": row.get("CPU_max_pct_of_1core"),
            "RAM_max_GB": self._gb(row.get("RAM_process_max_MB")),
            "GPU_mean_percent": row.get("GPU_util_avg_pct"),
            "GPU_max_percent": row.get("GPU_util_max_pct"),
            "VRAM_max_GB": self._gb(vram),
        }
        for prefix in ("Test10", "Test2026"):
            for m in ("RMSE", "MAE", "MBE", "nRMSE", "nMAE", "nMBE", "R2", "MASE"):
                core[f"{prefix}_{m}"] = row.get(f"{prefix}_{m}")
        rest = {k: v for k, v in row.items() if k not in core}
        core.update(rest)
        return core

    def _frame(self, df):
        days = self._complete_days(df)
        sub = df[df["date"].isin(days) & df["hour"].isin(self.eval_hours)]
        sub = sub.sort_values(["date", "hour"]).reset_index(drop=True)
        date = pd.to_datetime(sub["date"])
        return pd.DataFrame({
            "datetime": (date + pd.to_timedelta(sub["hour"].astype(int), unit="h")).dt.strftime("%Y-%m-%d %H:%M:%S"),
            "date": date.dt.strftime("%Y-%m-%d"),
            "hour": sub["hour"].astype(int).to_numpy(),
            "_target_in_data": sub[TARGET].to_numpy(dtype=float),
        })

    def _add_predictions(self, which, scen, df, true, pred, frame):
        if pred is None:
            return
        pred = np.asarray(pred, float).reshape(-1)
        true = None if true is None else np.asarray(true, float).reshape(-1)
        attr = f"_pred_{which}"
        table = getattr(self, attr, None)
        if table is None:
            base = self._frame(df) if df is not None else None
            if frame is not None and (base is None or len(base) != len(pred)):
                base = frame.copy()
                base = base.rename(columns={"timestamp": "datetime"})
                if TARGET in base.columns:
                    base["_target_in_data"] = base[TARGET].to_numpy(dtype=float)
                    base = base.drop(columns=[TARGET])
            if base is None or len(base) != len(pred):
                self.log(f"[{scen}] {which}: could not align {len(pred)} predictions with "
                         f"{0 if base is None else len(base)} timestamps", logging.WARNING)
                base = pd.DataFrame({"row": np.arange(len(pred))})
            if true is not None and "_target_in_data" in base.columns:
                if not np.allclose(base["_target_in_data"].to_numpy(), true, atol=1e-3, rtol=1e-6):
                    self.log(f"[{scen}] {which}: actual values returned by the model pipeline differ "
                             f"from the data at the same timestamps (alignment check failed)", logging.WARNING)
            base = base.drop(columns=[c for c in ["_target_in_data"] if c in base.columns])
            base[TARGET] = true if true is not None else np.nan
            table = base
        else:
            if true is not None and not np.allclose(table[TARGET].to_numpy(dtype=float), true, atol=1e-6, rtol=1e-9, equal_nan=True):
                self.log(f"[{scen}] {which}: actual values differ from scenario F0 (check alignment)", logging.WARNING)
        table[f"forecast_power_{scen}"] = pred
        setattr(self, attr, table)

    def _log_scenario(self, row):
        f = lambda v, d=3: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
        s = row["Scenario"]
        self.log(f"Scenario {s}: requested features {row['Requested_Features']}")
        self.log(f"Scenario {s}: selected hyperparameters {row['Best_Hyperparameters']}")
        self.log(f"Scenario {s}: grid {f(row['Grid_N_Experiments'])} experiments, avg {f(row['Grid_Avg_Time_Per_Experiment_s'])}s, "
                 f"total {f(row['Grid_Total_Time_s'], 1)}s")
        self.log(f"Scenario {s}: training ({row['Training_Source']}, data: {row['Final_Training_Data']}) "
                 f"start {row['Training_Start']} end {row['Training_End']} = {f(row['Training_Time_s'])}s "
                 f"({f(row['Training_Time_min'])} min) on {row['Device']}")
        if self.family == "DL":
            self.log(f"Scenario {s}: epochs run {f(row['Epochs_Run'])}/{f(row['Max_Epochs'])}, early stopping "
                     f"{'YES at epoch ' + str(row['Early_Stopping_Epoch']) if row['Early_Stopping_Triggered'] else 'NO'}, "
                     f"best epoch {f(row['Best_Epoch'])}, best val loss {f(row['Best_Validation_Loss'], 6)}")
        self.log(f"Scenario {s}: resources CPU avg/max {f(row['CPU_avg_pct_of_1core'], 1)}/{f(row['CPU_max_pct_of_1core'], 1)} % (of 1 core), "
                 f"RAM max {f(row['RAM_process_max_MB'], 1)} MB, GPU avg/max {f(row['GPU_util_avg_pct'], 1)}/{f(row['GPU_util_max_pct'], 1)} %, "
                 f"VRAM max (device) {f(row['VRAM_device_used_max_MB'], 1)} MB, torch max allocated {f(row['Torch_max_allocated_MB'], 1)} MB, "
                 f"samples {row['Resource_Samples']}")
        if row.get("Resource_Notes"):
            self.log(f"Scenario {s}: resource notes: {row['Resource_Notes']}")
        self.log(f"Scenario {s}: prediction time test10 {f(row['Test10_Prediction_Time_s'], 4)}s, "
                 f"test2026 {f(row['Test2026_Prediction_Time_s'], 4)}s, data prep {f(row['Data_Prep_Time_s'], 3)}s")
        for prefix in ("Validation", "Test10", "Test2026"):
            parts = [f"{k[len(prefix) + 1:]}={row[k]:.4f}" for k in row
                     if k.startswith(prefix + "_") and isinstance(row[k], float)
                     and k[len(prefix) + 1:] in ("RMSE", "MAE", "MBE", "nRMSE", "nMAE", "nMBE", "R2", "MASE")]
            self.log(f"Scenario {s}: {prefix:<10} " + ", ".join(parts))
        if row.get("Model_File"):
            self.log(f"Scenario {s}: final model saved to {row['Model_File']}")

    # -- outputs ---------------------------------------------------------
    def _summary_df(self):
        df = pd.DataFrame(self.records)
        return df

    def _training_code(self):
        out = {}
        for name in ("train_and_validate", "_silent_train", "train_quietly", "create_model", "build_model",
                     "_build_model", "build_parameter_grid", "build_valid_xgb_grid", "build_valid_svr_grid",
                     "iter_grid_configs", "_iter_grid", "make_loaders", "_make_train_loader",
                     "postprocess_predictions", "apply_prediction_rules"):
            obj = self.globals.get(name)
            if callable(obj):
                try:
                    out[name] = inspect.getsource(obj)
                except Exception:
                    pass
        return out

    def _settings(self):
        g = self.globals
        keys = ("MODEL_KIND", "MODEL_VARIANT", "SCRIPT_VARIANT", "SEQUENCE_LENGTH", "USE_16_HOUR_DATA",
                "HISTORICAL_IRRADIANCE", "FINAL_TRAIN_WITH_VALIDATION", "CLIP_NEGATIVE_PREDICTIONS",
                "MASK_NIGHT_HOURS", "NIGHT_HOURS", "GRID_CONFIG", "GRID_BATCH_SIZES", "FEATURE_SCENARIOS")
        return {k: _jsonable(g[k]) for k in keys if k in g}

    def write_outputs(self):
        """ONE CSV + ONE TXT for this script (new names, new folder)."""
        summary = self._summary_df()
        parts = []
        if len(summary):
            s = summary.copy()
            s.insert(0, "record_type", "scenario_summary")
            parts.append(s)
        for which in ("test10", "test2026"):
            t = getattr(self, f"_pred_{which}", None)
            if t is not None:
                t = t.copy()
                t.insert(0, "record_type", f"{which}_prediction")
                parts.append(t)
        if parts:
            _atomic_to_csv(pd.concat(parts, ignore_index=True, sort=False), self.csv_path)
        _atomic_write_text(self.txt_path, self._text_report(summary))

    def _training_settings_text(self):
        L = ["", "=" * 78, "SETTINGS NEEDED TO REBUILD THE SELECTED FINAL MODEL", "=" * 78,
             f"Seed: {SEED} (set_all_seeds(42) as in the validated campaign)",
             f"Development data: < {CUTOFF_DATE}"
             + (f" ({self.dev_dates[2]} days, {self.dev_dates[0]} .. {self.dev_dates[1]})" if hasattr(self, "dev_dates") else ""),
             "Split: " + ", ".join(f"{k}={v}" for k, v in self.split_counts.items()),
             "Selected hyperparameters per scenario: see the 'Selected hyperparameters' lines above "
             "and the Best_Hyperparameters / Hyperparameter_* columns of the CSV.",
             "Script settings: " + json.dumps(self._settings(), default=str)]
        code = self._training_code()
        if code:
            L += ["", "Training / model / grid code used (verbatim from the script):"]
            for name, src in code.items():
                L += ["", f"--- {name} ---", src.rstrip()]
        return L

    def _text_report(self, summary):
        f = lambda v, d=4: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
        L = ["=" * 78,
             "2026 TEMPORAL TEST RUN",
             f"Script  : {self.script_path.name}",
             f"Model   : {self.model}   Variant: {self.variant}   (label in script: {self.original_label})",
             f"Seed    : {SEED}    Selection metric: {self.selection_metric} (validation)",
             f"Data    : development < {CUTOFF_DATE} ; external temporal test >= {CUTOFF_DATE}",
             f"Split   : " + ", ".join(f"{k}={v}" for k, v in self.split_counts.items()),
             f"2026 test dates ({len(getattr(self, 'test2026_days', []))}): "
             + ", ".join(str(d) for d in getattr(self, "test2026_days", [])),
             f"Status  : {self.status}",
             "=" * 78]
        for r in self.records:
            L += ["", "-" * 78, f"Scenario {r['Scenario']}   features: {r['Requested_Features']}",
                  f"  Selected hyperparameters : {r['Best_Hyperparameters']}",
                  f"  Grid search              : {f(r['Grid_N_Experiments'])} experiments, average {f(r['Grid_Avg_Time_Per_Experiment_s'])} s per experiment, total {f(r['Grid_Total_Time_s'], 3)} s",
                  f"  Final model              : {r['Training_Source']} (training data: {r['Final_Training_Data']})",
                  f"  TRAINING TIME (final model, before testing): {f(r['Training_Time_s'])} s = {f(r['Training_Time_min'])} min",
                  f"  Training start / end     : {r['Training_Start']}  ->  {r['Training_End']}   device: {r['Device']}"]
            if self.family == "DL":
                es = f"YES, stopped at epoch {r['Early_Stopping_Epoch']}" if r["Early_Stopping_Triggered"] else "NO"
                L.append(f"  Epochs executed          : {f(r['Epochs_Run'])} of max {f(r['Max_Epochs'])}; early stopping {es} "
                         f"(patience {f(r.get('Early_Stopping_Patience'))}); best epoch {f(r['Best_Epoch'])}; best val loss {f(r['Best_Validation_Loss'], 6)}")
            L += [f"  Test time                : test 10% {f(r['Test10_Prediction_Time_s'])} s ; test 2026 {f(r['Test2026_Prediction_Time_s'])} s ; data preparation {f(r['Data_Prep_Time_s'])} s",
                  f"  Resources (training)     : CPU avg/max {f(r['CPU_avg_pct_of_1core'], 1)} / {f(r['CPU_max_pct_of_1core'], 1)} % of one core "
                  f"({f(r['CPU_avg_pct_of_machine'], 1)} / {f(r['CPU_max_pct_of_machine'], 1)} % of machine); RAM avg/max {f(r['RAM_process_avg_MB'], 1)} / {f(r['RAM_process_max_MB'], 1)} MB",
                  f"                             GPU {r.get('GPU_Name')}: util avg/max {f(r['GPU_util_avg_pct'], 1)} / {f(r['GPU_util_max_pct'], 1)} %; VRAM max device {f(r['VRAM_device_used_max_MB'], 1)} MB, "
                  f"process {f(r['VRAM_process_max_MB'], 1)} MB; torch max allocated {f(r['Torch_max_allocated_MB'], 1)} MB ({r['Resource_Samples']} samples)"]
            if r.get("Resource_Notes"):
                L.append(f"  Resource notes           : {r['Resource_Notes']}")
            L.append(f"  {'Errors':<10}{'RMSE':>10}{'MAE':>10}{'MBE':>10}{'nRMSE':>10}{'nMAE':>10}{'nMBE':>10}{'R2':>9}")
            for p in ("Validation", "Test10", "Test2026"):
                L.append(f"  {p:<10}" + "".join(
                    f"{f(r.get(f'{p}_{m}'), 4 if m.startswith('n') or m == 'R2' else 2):>{9 if m == 'R2' else 10}}"
                    for m in ("RMSE", "MAE", "MBE", "nRMSE", "nMAE", "nMBE", "R2")))
        L += self._training_settings_text()
        for which, title in (("test10", "TEST (10%) PREDICTIONS"), ("test2026", "2026 TEMPORAL TEST PREDICTIONS")):
            t = getattr(self, f"_pred_{which}", None)
            if t is not None:
                L += ["", "=" * 78, title, "=" * 78, t.to_csv(index=False)]
        log_text = "\n".join(self.log_lines)
        L += ["", "=" * 78, "EXECUTION LOG (warnings / errors included)", "=" * 78, log_text]
        return "\n".join(L) + "\n"

    def finalize(self, status="OK"):
        self.status = status
        total = time.perf_counter() - self.t_script0
        self.log("=" * 78)
        self.log(f"Finished with status {status} in {total:.1f}s ({total / 60:.1f} min); "
                 f"warnings logged: {self.warning_count}")
        self.log(f"Outputs: {self.csv_path.name} and {self.txt_path.name}")
        self.write_outputs()


# ---------------------------------------------------------------------------
# Entry point wrapper
# ---------------------------------------------------------------------------
def run_main(main_fn, script_file):
    """Create the Run, execute the unchanged main(), log any error, write outputs."""
    global RUN
    RUN = Run(script_file, module_globals=main_fn.__globals__)
    try:
        main_fn()
    except BaseException as exc:
        RUN.status = "FAILED"
        RUN.errors.append(f"{type(exc).__name__}: {exc}")
        scen = RUN.cur["Scenario"] if RUN.cur else "-"
        RUN.log(f"ERROR during scenario {scen}: {type(exc).__name__}: {exc}", logging.ERROR)
        RUN.log(traceback.format_exc(), logging.ERROR)
        try:
            RUN.finalize(status=f"FAILED (completed scenarios: {len(RUN.records)})")
        except Exception as exc2:
            RUN.log(f"could not write partial outputs: {exc2}", logging.ERROR)
        raise
    RUN.finalize(status="OK")
    print(f"\n[2026 temporal test] outputs written to:\n  {RUN.csv_path}\n  {RUN.txt_path}")


c26 = sys.modules[__name__]  # [2026 temporal test] the additions above are used as c26.*
# =============================================================================


# ============================================================
# MAMBA-MINIMAL VERSION
# ============================================================
# This is a pure-PyTorch Mamba-minimal implementation.
# It does NOT require the official mamba-ssm CUDA package.
# It uses a sequential selective scan, which is fine for T=16
# (16-hour daytime sequences, 05:00-20:00).
# Optional: plotly is used only for the final interactive HTML plot.
#
# Reference: Gu & Dao (2023), "Mamba: Linear-Time Sequence
# Modeling with Selective State Spaces"
# ============================================================

def set_all_seeds(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_all_seeds(42)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


g = torch.Generator()
g.manual_seed(42)


class Logger(object):
    def __init__(self, filename="mamba_minimal.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def make_safe_features_name(features, max_len=150):
    features_str = "_".join(features)
    safe_str = "".join(c if c.isalnum() or c == "_" else "_" for c in features_str)
    return safe_str[:max_len]


# ============================================================
# Mamba block — full math from mamba-minimal
# ============================================================
class MambaBlock(nn.Module):
    """
    Full Mamba SSM block implementing exactly:

        h_t = A_bar * h_{t-1} + B_bar * x_t
        y_t = C * h_t + D * x_t

    with ZOH discretization:
        A_bar = exp(delta * A)
        B_bar = (delta * A)^{-1} * (A_bar - I) * delta * B
              ≈ delta * B  (for small delta, used here as in mamba-minimal)

    This is the same math as official mamba-ssm, without the
    CUDA parallel scan kernel.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()

        self.d_model  = d_model
        self.d_state  = d_state
        self.d_conv   = d_conv
        self.expand   = expand
        self.d_inner  = int(expand * d_model)

        # Input projection: x -> z (gate) and x (signal)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Causal depthwise conv (local context)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,     # causal padding
        )

        self.act = nn.SiLU()

        # SSM projections: x -> B, C, delta
        self.x_proj = nn.Linear(self.d_inner, self.d_state + self.d_state + 1, bias=False)

        # Delta projection (input-dependent -- key Mamba selectivity)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)

        # A matrix: log-space for stability, shape (d_inner, d_state)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # D skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Pre-norm
        self.norm = nn.LayerNorm(d_model)

    def ssm(self, x):
        """
        Core SSM computation.
        x: (B, T, d_inner)
        returns y: (B, T, d_inner)
        """
        B, T, d = x.shape

        # A matrix
        A = -torch.exp(self.A_log).to(dtype=x.dtype)    # (d_inner, d_state)
        D = self.D.to(dtype=x.dtype)

        # Project to get delta, B_ssm, C_ssm
        x_dbl = self.x_proj(x)               # (B, T, d_state*2 + 1)
        delta_raw, B_ssm, C_ssm = x_dbl.split([1, self.d_state, self.d_state], dim=-1)

        # Input-dependent delta (softplus for positivity)
        delta = F.softplus(self.dt_proj(delta_raw))   # (B, T, d_inner)

        # Selective scan -- sequential ZOH
        # A_bar = exp(delta * A),  B_bar ~ delta * B  (simplified ZOH)
        h = torch.zeros(B, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []

        for t in range(T):
            delta_t = delta[:, t, :]          # (B, d_inner)
            B_t     = B_ssm[:, t, :]          # (B, d_state)
            C_t     = C_ssm[:, t, :]          # (B, d_state)
            x_t     = x[:, t, :]              # (B, d_inner)

            # Discretize A: exp(delta * A)
            dA = torch.exp(delta_t.unsqueeze(-1) * A.unsqueeze(0))

            # Discretize B: delta * B
            dB = delta_t.unsqueeze(-1) * B_t.unsqueeze(1)

            # State update
            h = dA * h + dB * x_t.unsqueeze(-1)

            # Output: C * h + D * x
            y_t = (C_t.unsqueeze(1) * h).sum(-1) + D * x_t

            ys.append(y_t.unsqueeze(1))

        return torch.cat(ys, dim=1)            # (B, T, d_inner)

    def forward(self, x):
        # x: (B, T, d_model)
        residual = x
        x = self.norm(x)

        B, T, _ = x.shape

        # Split into signal and gate
        xz   = self.in_proj(x)                 # (B, T, 2*d_inner)
        x_s, z = xz.chunk(2, dim=-1)           # each (B, T, d_inner)

        # Causal depthwise conv on signal
        x_s = x_s.transpose(1, 2)              # (B, d_inner, T)
        x_s = self.conv1d(x_s)[:, :, :T]       # causal: trim to T
        x_s = x_s.transpose(1, 2)              # (B, T, d_inner)
        x_s = self.act(x_s)

        # SSM
        y = self.ssm(x_s)

        # Gate
        y = y * self.act(z)

        # Output projection + residual
        out = self.out_proj(y)
        return residual + out


# ============================================================
# Full PV Mamba model
# ============================================================
class PVMambaMinimal(nn.Module):
    """
    PV forecasting model using embedded Mamba-minimal blocks.
    Same math as official mamba-ssm, no extra dependencies.

    Input : (batch, HOURS_PER_DAY, num_features)
    Output: (batch, HOURS_PER_DAY)
    """

    def __init__(
        self,
        num_features,
        d_model=64,
        num_layers=4,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
    ):
        super().__init__()

        self.input_proj = nn.Linear(num_features, d_model)

        self.layers = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(num_layers)
        ])

        self.dropouts   = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.output_linear = nn.Linear(d_model, 1)

    def forward(self, src):
        x = self.input_proj(src)

        for layer, drop in zip(self.layers, self.dropouts):
            residual = x
            x = layer(x)
            # MambaBlock already returns residual + branch_output.
            # Apply dropout only to the branch, not to the residual path.
            x = residual + drop(x - residual)

        x   = self.final_norm(x)
        out = self.output_linear(x)
        return out.squeeze(-1)    # (B, HOURS_PER_DAY)


# ============================================================
# Training / validation / prediction
# ============================================================
def train_and_validate(model, train_loader, val_loader, epochs=2000, lr=1e-3, device="cpu"):
    criterion = nn.HuberLoss()
    optimizer = torch.optim.NAdam(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, cooldown=2, threshold=0.0001
    )

    model.to(device)

    early_stopping_patience = 15
    early_stopping_delta    = 0.0001
    best_val_loss    = float("inf")
    patience_counter = 0
    best_model_state = None
    epochs_run       = 0

    _c26_best_epoch = None  # [2026 temporal test]
    for epoch in range(epochs):
        epochs_run += 1

        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)

        epoch_train_loss = train_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                preds   = model(X_batch)
                loss    = criterion(preds, y_batch)
                val_loss += loss.item() * X_batch.size(0)

        epoch_val_loss = val_loss / len(val_loader.dataset)
        scheduler.step(epoch_val_loss)

        if (best_val_loss - epoch_val_loss) > early_stopping_delta:
            best_val_loss    = epoch_val_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(model.state_dict())
            _c26_best_epoch = epoch + 1  # [2026 temporal test]
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            print(f"      [Early Stopping] Triggered at epoch {epoch + 1}.")
            print(
                f"      Final Epoch -> "
                f"Train Loss: {epoch_train_loss:.6f} | "
                f"Val Loss: {epoch_val_loss:.6f} | "
                f"Best Val Loss: {best_val_loss:.6f}"
            )
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    c26.note_training(  # [2026 temporal test] epochs / early-stopping information
        epochs_run=epochs_run, max_epochs=epochs,
        early_stopped=patience_counter >= early_stopping_patience,
        best_epoch=_c26_best_epoch, best_val_loss=best_val_loss,
        patience=early_stopping_patience,
    )
    return model, epochs_run, best_val_loss


def predict_and_calculate_metrics(model, data_loader, scaler_y, device="cpu"):
    model.to(device)
    model.eval()

    all_preds = []
    all_trues = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            preds   = model(X_batch).cpu().numpy()
            all_preds.append(preds)
            all_trues.append(y_batch.numpy())

    all_preds = np.concatenate(all_preds)
    all_trues = np.concatenate(all_trues)

    # 16-hour daytime sequences (05:00-20:00) -- no night hours remain, so
    # there is nothing left to mask to zero.
    all_preds = scaler_y.inverse_transform(all_preds.reshape(-1, 1)).reshape(-1, HOURS_PER_DAY)
    all_trues = scaler_y.inverse_transform(all_trues.reshape(-1, 1)).reshape(-1, HOURS_PER_DAY)

    all_preds[all_preds < 0] = 0.0

    metrics = calculate_metrics(all_trues, all_preds)
    return metrics


# ============================================================
# Main
# ============================================================

# ==========================================
# F0, F1, F2, F3 scenario execution and compact output
# ==========================================
import contextlib
import io
import itertools
import json
from pathlib import Path

FEATURE_SCENARIOS = {
    'F0': ['G_tilted_HDKR_forecast', 'temp_fore'],
    'F1': ['G_tilted_HDKR_forecast', 'temp_fore', 'sun_elevation', 'sun_azimuth'],
    'F2': ['G_tilted_HDKR_forecast', 'temp_fore', 'total_cloud_cover', 'low_cloud_cover', 'medium_cloud_cover', 'high_cloud_cover'],
    'F3': ['G_tilted_HDKR_forecast', 'temp_fore', 'sun_elevation', 'sun_azimuth', 'total_cloud_cover', 'low_cloud_cover', 'medium_cloud_cover', 'high_cloud_cover'],
}

TARGET_COLUMN = "power_cittadella"
FORECAST_IRRADIANCE_COLUMN = "G_tilted_HDKR_forecast"
HISTORICAL_IRRADIANCE_COLUMN = "tilted_rad_cittadella_filled"
MODEL_CLASS_NAME = "PVMambaMinimal"
MODEL_LABEL = "Mamba_Minimal_16h"
MODEL_FAMILY = "mamba"
SCRIPT_VARIANT = "16h"


def _resolve_input_path(base_dir):
    exact_path = base_dir / "Effective cloud with physical model_filtered_update.xlsx"
    if exact_path.exists():
        return exact_path

    matches = sorted(base_dir.glob("Effective cloud with physical model_filtered_update*.xlsx"))
    if matches:
        return matches[-1]

    raise FileNotFoundError(
        "Could not find 'Effective cloud with physical model_filtered_update.xlsx' "
        "or a numbered copy in the script directory."
    )


def _as_float_metrics(metrics):
    clean = {}
    for key, value in metrics.items():
        array_value = np.asarray(value)
        if array_value.size == 1:
            clean[str(key)] = float(array_value.reshape(-1)[0])
    return clean


def _metric_text(metrics):
    lines = []
    for key, value in metrics.items():
        lines.append(f"  {key}: {value:.6f}")
    return lines


def _silent_train(model, train_loader, val_loader, lr, device):
    # Existing training methodology is unchanged. Only its internal progress
    # messages are suppressed so the terminal shows the requested summary.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return train_and_validate(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=2000,
            lr=lr,
            device=device,
        )


def _make_train_loader(dataset, batch_size):
    generator = torch.Generator()
    generator.manual_seed(42)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def _make_eval_loader(dataset, batch_size):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def _build_model(num_features, config):
    model_class = globals()[MODEL_CLASS_NAME]

    if MODEL_FAMILY == "mamba":
        return model_class(
            num_features=num_features,
            d_model=config["d_model"],
            num_layers=config["Num_Layers"],
            d_state=config["d_state"],
            d_conv=config["d_conv"],
            expand=config["expand"],
            dropout=config["Dropout"],
        )

    return model_class(
        num_features=num_features,
        hidden_size=config["Hidden_Size"],
        num_layers=config["Num_Layers"],
        dropout=config["Dropout"],
    )


def _iter_grid():
    if MODEL_FAMILY == "mamba":
        d_model_list = [32, 64]
        layers_list = [1, 2]
        d_state_list = [4, 8]
        dropout_list = [0.0, 0.1, 0.2]
        lr_list = [0.05, 0.01, 0.005, 0.001, 0.0005]
        batch_size_list = [16, 32, 64]

        for d_model, num_layers, d_state, dropout, batch_size, lr in itertools.product(
            d_model_list,
            layers_list,
            d_state_list,
            dropout_list,
            batch_size_list,
            lr_list,
        ):
            yield {
                "d_model": d_model,
                "Num_Layers": num_layers,
                "d_state": d_state,
                "d_conv": 4,
                "expand": 2,
                "Dropout": dropout,
                "Batch_Size": batch_size,
                "LR": lr,
            }
        return

    hidden_size_list = [32, 64]
    layers_list = [1, 2]
    dropout_list = [0.0, 0.1, 0.2]
    lr_list = [0.05, 0.01, 0.005, 0.001, 0.0005]
    batch_size_list = [64, 32, 16]

    for hidden_size, num_layers, dropout, batch_size, lr in itertools.product(
        hidden_size_list,
        layers_list,
        dropout_list,
        batch_size_list,
        lr_list,
    ):
        yield {
            "Hidden_Size": hidden_size,
            "Num_Layers": num_layers,
            "Dropout": dropout,
            "Batch_Size": batch_size,
            "LR": lr,
        }


def _predict_metrics_and_arrays(model, data_loader, scaler_y, device, sequence_length, mask_night):
    model.to(device)
    model.eval()

    prediction_batches = []
    true_batches = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            predictions = model(X_batch).cpu().numpy()
            prediction_batches.append(predictions)
            true_batches.append(y_batch.numpy())

    predictions_scaled = np.concatenate(prediction_batches)
    true_scaled = np.concatenate(true_batches)

    predictions = scaler_y.inverse_transform(
        predictions_scaled.reshape(-1, 1)
    ).reshape(-1, sequence_length)

    true_values = scaler_y.inverse_transform(
        true_scaled.reshape(-1, 1)
    ).reshape(-1, sequence_length)

    predictions[predictions < 0] = 0.0

    if mask_night:
        night_hours = [0, 1, 2, 3, 4, 21, 22, 23]
        predictions[:, night_hours] = 0.0

    metrics = _as_float_metrics(calculate_metrics(true_values, predictions))
    return metrics, predictions.reshape(-1), true_values.reshape(-1)


def _build_aligned_test_rows(test_df, sequence_hours):
    work = test_df[test_df["hour"].isin(sequence_hours)].copy()
    work = work.sort_values(["date", "hour"]).reset_index(drop=True)

    valid_days = []
    required_hours = list(sequence_hours)
    for day, group in work.groupby("date", sort=True):
        observed_hours = group.sort_values("hour")["hour"].tolist()
        if observed_hours == required_hours:
            valid_days.append(day)

    aligned = work[work["date"].isin(valid_days)].copy()
    aligned = aligned.sort_values(["date", "hour"]).reset_index(drop=True)
    return aligned[["date", "hour"]]


def _scenario_model_features(display_features):
    if SCRIPT_VARIANT != "historical":
        return list(display_features)

    return [
        HISTORICAL_IRRADIANCE_COLUMN if feature == FORECAST_IRRADIANCE_COLUMN else feature
        for feature in display_features
    ]


def _prepare_test_dataframe(test_df):
    test_for_model = test_df.copy()
    if SCRIPT_VARIANT == "historical":
        test_for_model[HISTORICAL_IRRADIANCE_COLUMN] = test_for_model[
            FORECAST_IRRADIANCE_COLUMN
        ]
    return test_for_model


def main():
    base_dir = Path(__file__).resolve().parent
    script_base_name = Path(__file__).stem
    csv_path = base_dir / f"{script_base_name}.csv"
    txt_path = base_dir / f"{script_base_name}.txt"
    input_path = _resolve_input_path(base_dir)

    # [2026 temporal test] only data BEFORE 2026 enter the (unchanged) pipeline;
    # the 2026 days are kept apart in c26.RUN.df_2026 for the external test.
    df = c26.RUN.load_data(load_and_preprocess_data, str(input_path))

    required_columns = {
        TARGET_COLUMN,
        "date",
        "hour",
        *[feature for features in FEATURE_SCENARIOS.values() for feature in features],
    }
    if SCRIPT_VARIANT == "historical":
        required_columns.add(HISTORICAL_IRRADIANCE_COLUMN)

    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns in the input data: {missing_columns}")

    train_df, val_df, test_df = split_data_by_month(df)
    c26.RUN.set_splits(train_df, val_df, test_df)  # [2026 temporal test]

    if SCRIPT_VARIANT == "16h":
        sequence_hours = list(USED_HOURS)
        sequence_length = int(HOURS_PER_DAY)
        mask_night = False
    else:
        sequence_hours = list(range(24))
        sequence_length = 24
        mask_night = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report_lines = [
        f"Script: {Path(__file__).name}",
        f"Model: {MODEL_LABEL}",
        f"Target: {TARGET_COLUMN}",
        "",
    ]

    summary_rows = []
    prediction_table = None
    reference_dates = None
    reference_hours = None
    reference_actual = None

    for scenario_name, display_features in FEATURE_SCENARIOS.items():
        c26.RUN.begin_scenario(scenario_name)  # [2026 temporal test]
        model_features = _scenario_model_features(display_features)

        _c26_prep_t0 = time.perf_counter()  # [2026 temporal test]
        train_dataset = PVDataset(
            train_df,
            model_features,
            TARGET_COLUMN,
            is_train=True,
        )
        val_dataset = PVDataset(
            val_df,
            model_features,
            TARGET_COLUMN,
            scaler_X=train_dataset.scaler_X,
            scaler_y=train_dataset.scaler_y,
            is_train=False,
        )

        test_df_for_model = _prepare_test_dataframe(test_df)
        test_dataset = PVDataset(
            test_df_for_model,
            model_features,
            TARGET_COLUMN,
            scaler_X=train_dataset.scaler_X,
            scaler_y=train_dataset.scaler_y,
            is_train=False,
        )
        c26.RUN.note_data_prep(time.perf_counter() - _c26_prep_t0)  # [2026 temporal test]

        best_config = None
        best_val_metrics = None
        best_val_rmse = float("inf")
        best_epochs_run = None
        best_val_loss = None
        grid_times = []

        _c26_grid_t0 = time.perf_counter()  # [2026 temporal test]
        for config in _iter_grid():
            set_all_seeds(42)

            train_loader = _make_train_loader(
                train_dataset,
                config["Batch_Size"],
            )
            val_loader = _make_eval_loader(
                val_dataset,
                config["Batch_Size"],
            )

            model = _build_model(len(model_features), config)
            experiment_start = time.time()

            trained_model, epochs_run, experiment_best_val_loss = _silent_train(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                lr=config["LR"],
                device=device,
            )

            val_metrics, _, _ = _predict_metrics_and_arrays(
                model=trained_model,
                data_loader=val_loader,
                scaler_y=train_dataset.scaler_y,
                device=device,
                sequence_length=sequence_length,
                mask_night=mask_night,
            )

            experiment_time = time.time() - experiment_start
            grid_times.append(experiment_time)

            if val_metrics["RMSE"] < best_val_rmse:
                best_val_rmse = val_metrics["RMSE"]
                best_config = dict(config)
                best_val_metrics = dict(val_metrics)
                best_epochs_run = int(epochs_run)
                best_val_loss = float(experiment_best_val_loss)

            del trained_model, model, train_loader, val_loader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        c26.RUN.note_grid(time.perf_counter() - _c26_grid_t0, len(grid_times))  # [2026 temporal test]

        if best_config is None:
            raise RuntimeError(f"No valid grid-search experiment completed for {scenario_name}.")

        average_grid_time = float(np.mean(grid_times))

        set_all_seeds(42)
        final_train_loader = _make_train_loader(
            train_dataset,
            best_config["Batch_Size"],
        )
        final_val_loader = _make_eval_loader(
            val_dataset,
            best_config["Batch_Size"],
        )
        test_loader = _make_eval_loader(
            test_dataset,
            best_config["Batch_Size"],
        )

        final_model = _build_model(len(model_features), best_config)
        final_start = time.time()

        with c26.RUN.training_phase(device=device) as _c26_training:  # [2026 temporal test] TRAINING TIME (before any test)
            final_model, final_epochs_run, final_best_val_loss = _silent_train(
                model=final_model,
                train_loader=final_train_loader,
                val_loader=final_val_loader,
                lr=best_config["LR"],
                device=device,
            )

        _c26_t10 = time.perf_counter()  # [2026 temporal test]
        test_metrics, test_predictions, test_actual = _predict_metrics_and_arrays(
            model=final_model,
            data_loader=test_loader,
            scaler_y=train_dataset.scaler_y,
            device=device,
            sequence_length=sequence_length,
            mask_night=mask_night,
        )
        _c26_test10_time = time.perf_counter() - _c26_t10  # [2026 temporal test]

        final_train_plus_test_time = time.time() - final_start
        # [2026 temporal test] external temporal test of the SAME selected final model
        _c26_m26 = _c26_p26 = _c26_t26 = _c26_time26 = None
        if c26.RUN.has_2026:
            _c26_p0 = time.perf_counter()
            _c26_ds26 = PVDataset(
                _prepare_test_dataframe(c26.RUN.df_2026), model_features, TARGET_COLUMN,
                scaler_X=train_dataset.scaler_X, scaler_y=train_dataset.scaler_y, is_train=False,
            )
            _c26_loader26 = _make_eval_loader(_c26_ds26, best_config["Batch_Size"])
            c26.RUN.note_data_prep(time.perf_counter() - _c26_p0)
            _c26_s26 = time.perf_counter()
            _c26_m26, _c26_p26, _c26_t26 = _predict_metrics_and_arrays(model=final_model, data_loader=_c26_loader26, scaler_y=train_dataset.scaler_y, device=device, sequence_length=sequence_length, mask_night=mask_night)
            _c26_time26 = time.perf_counter() - _c26_s26
        c26.RUN.store_final(
            model=final_model, scalers=(train_dataset.scaler_X, train_dataset.scaler_y), training=_c26_training,
            test10_time=_c26_test10_time, test2026_metrics=_c26_m26, test2026_pred=_c26_p26,
            test2026_true=_c26_t26, test2026_time=_c26_time26, final_training_data="train",
        )

        aligned_rows = _build_aligned_test_rows(test_df, sequence_hours)
        if len(aligned_rows) != len(test_predictions):
            raise RuntimeError(
                f"Test timestamp alignment failed for {scenario_name}: "
                f"{len(aligned_rows)} timestamps versus {len(test_predictions)} predictions."
            )

        current_dates = aligned_rows["date"].astype(str).to_numpy()
        current_hours = aligned_rows["hour"].to_numpy()

        if prediction_table is None:
            datetimes = pd.to_datetime(aligned_rows["date"]) + pd.to_timedelta(
                aligned_rows["hour"], unit="h"
            )
            prediction_table = pd.DataFrame({
                "record_type": "test_prediction",
                "datetime": datetimes.astype(str),
                "date": current_dates,
                "hour": current_hours,
                TARGET_COLUMN: test_actual,
            })
            reference_dates = current_dates.copy()
            reference_hours = current_hours.copy()
            reference_actual = test_actual.copy()
        else:
            if not np.array_equal(reference_dates, current_dates):
                raise RuntimeError(f"Test dates differ in scenario {scenario_name}.")
            if not np.array_equal(reference_hours, current_hours):
                raise RuntimeError(f"Test hours differ in scenario {scenario_name}.")
            if not np.allclose(reference_actual, test_actual, rtol=1e-7, atol=1e-7):
                raise RuntimeError(f"Actual test power differs in scenario {scenario_name}.")

        prediction_table[f"forecast_power_{scenario_name}"] = test_predictions

        terminal_lines = [
            "=" * 70,
            f"Scenario: {scenario_name}",
            f"Features: {display_features}",
            f"Best hyperparameters: {best_config}",
            "Best validation experiment errors:",
            *_metric_text(best_val_metrics),
            "Final test errors:",
            *_metric_text(test_metrics),
            f"Average grid-search time per experiment: {average_grid_time:.6f} seconds",
            f"Final train + test time: {final_train_plus_test_time:.6f} seconds",
        ]

        print("\n".join(terminal_lines))
        report_lines.extend(terminal_lines)
        report_lines.append("")

        summary_row = {
            "record_type": "scenario_summary",
            "Script": Path(__file__).name,
            "Model": MODEL_LABEL,
            "Scenario": scenario_name,
            "Features": json.dumps(display_features),
            "Internal_Model_Features": json.dumps(model_features),
            "Best_Hyperparameters": json.dumps(best_config, sort_keys=True),
            "Best_Grid_Epochs_Run": best_epochs_run,
            "Best_Grid_Validation_Loss": best_val_loss,
            "Final_Epochs_Run": int(final_epochs_run),
            "Final_Best_Validation_Loss": float(final_best_val_loss),
            "Average_Grid_Search_Time_Per_Experiment_Seconds": average_grid_time,
            "Final_Train_Plus_Test_Time_Seconds": final_train_plus_test_time,
        }
        summary_row.update({f"Validation_{key}": value for key, value in best_val_metrics.items()})
        summary_row.update({f"Test_{key}": value for key, value in test_metrics.items()})
        summary_rows.append(summary_row)
        c26.RUN.record(  # [2026 temporal test]
            display_features, model_features, best_config, best_val_metrics, test_metrics,
            avg_grid_time=average_grid_time, test10_true=test_actual, test10_pred=test_predictions,
            best_epochs_grid=best_epochs_run, best_val_loss_grid=best_val_loss,
        )

        del final_model, final_train_loader, final_val_loader, test_loader
        del train_dataset, val_dataset, test_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_table = pd.DataFrame(summary_rows)
    combined_output = pd.concat(
        [summary_table, prediction_table],
        ignore_index=True,
        sort=False,
    )
    pass  # [2026 temporal test] outputs are written by c26 (one CSV + one TXT, new names)

    report_lines.extend([
        "=" * 70,
        "TEST DATA: actual power and F0, F1, F2, F3 forecasts on identical timestamps",
        "=" * 70,
        prediction_table.to_string(index=False),
    ])
    pass  # [2026 temporal test] outputs are written by c26 (one CSV + one TXT, new names)


if __name__ == "__main__":
    # Total wall-clock time of this script; all modelling logic remains unchanged.
    import time as _total_time
    import os as _total_os
    from pathlib import Path
    import pandas as _total_pd

    _file_start = _total_time.perf_counter()
    c26.run_main(main, __file__)
    _file_elapsed = _total_time.perf_counter() - _file_start
    _file_csv = Path(__file__).with_suffix('.csv')
    if _file_csv.is_file():
        _file_df = _total_pd.read_csv(_file_csv)
        _file_df["Total_File_Execution_Time_s"] = _file_elapsed
        _file_tmp = _file_csv.with_name(_file_csv.name + ".timing.tmp")
        _file_df.to_csv(_file_tmp, index=False)
        _total_os.replace(_file_tmp, _file_csv)
    print(f"Total file execution time: {_file_elapsed:.2f} seconds", flush=True)
  # [2026 temporal test] runs the unchanged main()
