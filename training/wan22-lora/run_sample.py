"""Render test clips from a trained LoRA on a RunPod pod, under a dollar cap; tear the pod down by ID.

    python run_sample.py --dataset ds.zip --kit-ref <commit> --job-prefix jobs/<name> --out out/test --max-usd 1

The pod runs <job-prefix>/sample.sh from R2. That script fetches the LoRA from runs/<src_run>/, loads it as
network.pretrained_lora_path in an ai-toolkit job (<job-prefix>/job.yaml) with steps 1 and lr 1e-9 and
sample_every 1, so ai-toolkit renders the job's sample prompts, then uploads them to runs/<run_id>/.
Same pod rules as run_pod.py: 24 GB GPUs only, CUDA 12.x hosts, GPU preflight, --max-usd / --max-hours.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

GQL = "https://api.runpod.io/graphql"
IMAGE = "ostris/aitoolkit:0.11.2@sha256:54d950ed4b6ca049e3c185a0749199289704b74d6c4b090e0a820dddfae8e063"
GPUS = ("NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 4090", "NVIDIA RTX A5000")   # 24 GB only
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
    pre = '( for t in 1 2 3; do python -c "import torch; torch.zeros(1).cuda()" 2>/pf.txt && exit 0; sleep 20; done; exit 1 )'   # retry CUDA init 3x, else report
    cmd = (f"bash -c 'curl -fsSL {r2url} -o /r2.py && pip install -q --break-system-packages boto3; "
           f"if {pre}; then python /r2.py get {args.job_prefix}/sample.sh /sample.sh && bash /sample.sh; "
           f"else python /r2.py status $RUN_ID failed \"gpu-preflight $(tail -n 2 /pf.txt)\"; fi; sleep infinity'")
    last = None
    for gpu in GPUS:
        q = """mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i) {
                 id costPerHr machineId gpuCount } }"""
        i = {"cloudType": "ALL", "gpuCount": 1, "gpuTypeId": gpu, "name": f"zaffy-lora-test-{run_id}",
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
    ap.add_argument("--job-prefix", default="jobs/lora_test", help="R2 prefix holding sample.sh and job.yaml")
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
        rate = float(state["pod"]["costPerHr"]); t0 = time.time(); stage = ""
        print(f"run {run_id}: pod {state['pod']['id']} machine {state['pod'].get('machineId')} {state['pod']['gpu']} ${rate}/h, cap ${args.max_usd}", flush=True)
        while True:
            time.sleep(60)
            hours = (time.time() - t0) / 3600; est = hours * rate
            s = json.loads(r2("read-status", run_id) or "{}")
            if s.get("stage") != stage:
                stage = s.get("stage", ""); print(f"{hours*60:5.0f} min  ${est:.2f}  stage={stage} {s.get('note','')}", flush=True)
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
