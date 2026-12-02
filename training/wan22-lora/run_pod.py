"""Run one Wan2.2 LoRA training on a RunPod GPU pod, under a dollar cap, and tear it down by ID.

    RUNPOD_API_KEY=... BUCKET_...=... python run_pod.py --dataset zaffy_v1.zip --kit-ref <commit> \\
        --out out/zaffy_v1 --max-usd 4 [--steps 2000 --rank 32 --lr 1e-4]

1. uploads the dataset zip to R2 datasets/<run_id>.zip (credentials from the BUCKET_* env);
2. creates a 24 GB pod (RTX 4090 -> RTX 3090 -> RTX A5000; never larger) running
   ostris/aitoolkit:0.11.2 with pod_train.sh from comfy-images at --kit-ref; R2 credentials reach
   the pod only as RunPod secret references {{ RUNPOD_SECRET_r2_* }};
3. records the pod ID in <out>/created.json before anything else, polls runs/<run_id>/status.json;
4. stops when the stage is done/failed, the estimate (uptime x costPerHr) would pass --max-usd,
   or --max-hours passes; downloads runs/<run_id>/ to <out>; terminates the pod by ID in `finally`
   and checks it is gone. `--teardown <out>/created.json` repeats the teardown.
RunPod Billing is the source of truth; the printed cost is an estimate.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

GQL = "https://api.runpod.io/graphql"
# 0.11.2 (CUDA 12.8): 0.13.43 caches text embeddings in batches of 16 and runs out of VRAM on 24 GB
IMAGE = "ostris/aitoolkit:0.11.2@sha256:54d950ed4b6ca049e3c185a0749199289704b74d6c4b090e0a820dddfae8e063"
GPUS = ("NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 3090", "NVIDIA RTX A5000")   # 24 GB only
SECRETS = {"BUCKET_ENDPOINT_URL": "r2_endpoint_url", "BUCKET_NAME": "r2_bucket",
           "BUCKET_ACCESS_KEY_ID": "r2_access_key_id", "BUCKET_SECRET_ACCESS_KEY": "r2_secret_access_key"}
HERE = Path(__file__).resolve().parent


def gql(query: str, variables: dict | None = None) -> dict:
    key = os.environ["RUNPOD_API_KEY"]
    req = urllib.request.Request(GQL, data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": "comfy-images-train"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.loads(r.read())
    if body.get("errors"):
        raise RuntimeError(json.dumps(body["errors"])[:500])
    return body["data"]


def r2(*args: str) -> str:
    return subprocess.run([sys.executable, str(HERE / "r2.py"), *args], check=True,
                          capture_output=True, text=True).stdout


def create_pod(run_id: str, args: argparse.Namespace) -> dict:
    env = [{"key": k, "value": "{{ RUNPOD_SECRET_%s }}" % v} for k, v in SECRETS.items()]
    env += [{"key": k, "value": str(v)} for k, v in
            {"RUN_ID": run_id, "KIT_REF": args.kit_ref, "STEPS": args.steps, "RANK": args.rank, "LR": args.lr,
              "ART_REPEATS": args.art_repeats, "RENDER_REPEATS": args.render_repeats}.items()]
    url = f"https://raw.githubusercontent.com/darkrsa/comfy-images/{args.kit_ref}/training/wan22-lora/pod_train.sh"
    r2url = url.rsplit("/", 1)[0] + "/r2.py"
    # some RunPod hosts fail CUDA init ("CUDA unknown error"): retry 3x, else report and let the runner move on
    pre = '( for t in 1 2 3; do python -c "import torch; torch.zeros(1).cuda()" 2>/pf.txt && exit 0; sleep 20; done; exit 1 )'
    cmd = (f"bash -c 'curl -fsSL {url} -o /pod_train.sh && curl -fsSL {r2url} -o /r2.py && "
           f"pip install -q --break-system-packages boto3; if {pre}; then bash /pod_train.sh; "
           f"else python /r2.py status $RUN_ID failed \"gpu-preflight $(tail -n 2 /pf.txt)\"; fi; sleep infinity'")
    last = None
    for gpu in GPUS:
        q = """mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i) {
                 id costPerHr machineId gpuCount } }"""
        i = {"cloudType": "ALL", "gpuCount": 1, "gpuTypeId": gpu, "name": f"zaffy-lora-{run_id}",
             "imageName": IMAGE, "containerDiskInGb": 120, "volumeInGb": 0, "minMemoryInGb": 64,
             "minVcpuCount": 8, "dockerArgs": cmd, "env": env, "ports": "",
             "allowedCudaVersions": ["12.8", "12.9"]}   # CUDA 12.8 image. 2026-12-01: with 13.0 allowed 7 of 8 4090 pods failed CUDA init; 12.x + retries: 0 of 3
        try:
            pod = gql(q, {"i": i})["podFindAndDeployOnDemand"]   # never drop the driver filter
            if pod and pod.get("id"):
                return {**pod, "gpu": gpu}
        except RuntimeError as exc:   # no stock for this GPU: try the next one
            last = exc
            print(f"{gpu}: {exc}", flush=True)
    raise RuntimeError(f"no 24 GB pod available: {last}")


def step_seconds(run_id: str, steps: int, out: Path) -> float | None:
    """Seconds per training step from the tqdm line in the synced pod.log, once past step 60."""
    log = out / "pod.log"
    try:
        r2("get", f"runs/{run_id}/pod.log", str(log))
        last = [m for m in re.findall(rf"(\d+)/{steps} \[[^\]]*?([\d.]+)s/it", log.read_text(errors="ignore"))]
    except Exception:   # log not synced yet
        return None
    if not last or int(last[-1][0]) < 60:
        return None
    return float(last[-1][1])


def teardown(state_file: Path) -> None:
    state = json.loads(state_file.read_text())
    pid = state.get("pod", {}).get("id")
    if not pid:
        return
    gql("mutation($p: String!) { podTerminate(input: {podId: $p}) }", {"p": pid})
    gone = gql("query($p: String!) { pod(input: {podId: $p}) { id } }", {"p": pid})["pod"] is None
    state["terminated"] = gone
    state_file.write_text(json.dumps(state, indent=2))
    print(f"pod {pid} terminated: {gone}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset"); ap.add_argument("--kit-ref"); ap.add_argument("--out", required=True)
    ap.add_argument("--max-usd", type=float, default=4.0); ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--art-repeats", type=int, default=2); ap.add_argument("--render-repeats", type=int, default=1)
    ap.add_argument("--lr", default="1e-4"); ap.add_argument("--teardown", metavar="CREATED_JSON")
    ap.add_argument("--max-sec-per-step", type=float, default=5.0,
                    help="fail the run (and free the pod) if training is slower than this after 60 steps")
    args = ap.parse_args(argv)
    if args.teardown:
        teardown(Path(args.teardown)); return 0
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); state_file = out / "created.json"
    run_id = time.strftime("%Y%m%d-%H%M") + "-" + uuid.uuid4().hex[:6]
    r2("put", args.dataset, f"datasets/{run_id}.zip")
    state: dict = {"run_id": run_id, "started": time.time()}
    state_file.write_text(json.dumps(state, indent=2))
    rc = 1
    try:
        state["pod"] = create_pod(run_id, args)
        state_file.write_text(json.dumps(state, indent=2))
        rate = float(state["pod"]["costPerHr"]); t0 = time.time(); stage = ""; speed_checked = False
        print(f"run {run_id}: pod {state['pod']['id']} machine {state['pod'].get('machineId')} {state['pod']['gpu']} ${rate}/h, cap ${args.max_usd}", flush=True)
        while True:
            time.sleep(60)
            hours = (time.time() - t0) / 3600; est = hours * rate
            s = json.loads(r2("read-status", run_id) or "{}")
            if s.get("stage") != stage:
                stage = s.get("stage", ""); print(f"{hours*60:5.0f} min  ${est:.2f}  stage={stage} {s.get('note','')}", flush=True)
            if stage == "train" and not speed_checked:
                sec = step_seconds(run_id, args.steps, out)
                if sec is not None:
                    speed_checked = True; print(f"speed {sec:.1f} s/step", flush=True)
                    if sec > args.max_sec_per_step:
                        r2("status", run_id, "failed", f"slow host {sec:.1f} s/step")
                        print(f"slow host: {sec:.1f} s/step > {args.max_sec_per_step}", flush=True)
                        rc = 1; break
            if stage in ("done", "failed"):
                rc = 0 if stage == "done" else 1; break
            if est + rate / 60 > args.max_usd or hours > args.max_hours:
                print(f"stopping: estimate ${est:.2f} / {hours:.1f} h reached the cap", flush=True); break
        state["estimate_usd"] = round((time.time() - t0) / 3600 * rate, 3)
    finally:
        try:
            r2("get-dir", run_id, str(out / "result"))
        except Exception as exc:   # keep going to teardown
            print(f"download failed: {exc}", flush=True)
        state_file.write_text(json.dumps(state, indent=2))
        teardown(state_file)
        print(f"estimate ${state.get('estimate_usd')}; outputs in {out/'result'}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
