"""Measure in-house TwoStreamYOLOX latency on the val split (GPU, batch 1).

    python tools/time_inhouse.py --out results/external-2026-12-08/inhouse_speed.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from mmengine.logging.history_buffer import HistoryBuffer
torch.serialization.add_safe_globals([HistoryBuffer])
from mmengine import Config
from mmengine.registry import init_default_scope, MODELS
from mmengine.runner import Runner, load_checkpoint
import aodet.datasets  # noqa: F401,F403
import aodet.models  # noqa: F401,F403
from aodet.cuda_compat import install_nms_cpu_fallback
install_nms_cpu_fallback()

CASES = {
    "bcam": ("configs/f2/e11_bcam_camera_only_yoloxs.py",
             "work_dirs/e11_bcam_camera_only_yoloxs_seed0/epoch_304.pth"),
    "b0": ("configs/f2/e11_b0_sonar_only_yoloxs.py",
           "work_dirs/e11_b0_sonar_only_yoloxs_seed0/epoch_304.pth"),
    "b2": ("configs/f2/e11_b2_cross_attn_nominal_yoloxs.py",
           "work_dirs/e11_b2_cross_attn_nominal_yoloxs_seed0/epoch_304.pth"),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60)
    args = ap.parse_args()
    res = {}
    for arm, (cfg_p, ckpt) in CASES.items():
        cfg = Config.fromfile(cfg_p)
        init_default_scope("mmdet")
        model = MODELS.build(cfg.model)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(arm, "missing", len(missing), "unexpected", len(unexpected))
        model.to("cuda:0").eval()
        dl = Runner.build_dataloader(cfg.test_dataloader)
        n, t0, first = 0, None, True
        with torch.no_grad():
            with torch.cuda.device(0):
                for batch in dl:
                    prepped = model.data_preprocessor(batch, False)
                    with torch.autocast("cuda", dtype=torch.float16):
                        model.predict(prepped["inputs"], prepped["data_samples"])
                    torch.cuda.synchronize()
                    if first:
                        t0 = time.perf_counter(); first = False
                    n += 1
                    if n >= args.iters:
                        break
        ms = (time.perf_counter() - t0) / n * 1000
        res[arm] = {"ms_per_image": round(ms, 2),
                    "params_m": round(sum(p.numel() for p in model.parameters())/1e6, 2)}
        print(arm, res[arm])
    json.dump(res, open(args.out, "w"), indent=2)

if __name__ == "__main__":
    main()
