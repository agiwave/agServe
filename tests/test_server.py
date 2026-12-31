#!/usr/bin/env python3
"""End-to-end HTTP tests for agserve-server.

Starts a real server process with a small GGUF model and exercises:
  * health / model discovery / static console hosting
  * OpenAI chat completions (non-stream + SSE stream) and determinism
  * Anthropic messages and Ollama generate/chat compatibility
  * admin monitoring API, Prometheus metrics, concurrent requests
Skips cleanly when the model file is not available.
"""
import argparse
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILURES = 0


def check(cond, msg, detail=""):
    global FAILURES
    if cond:
        print(f"  ok: {msg}")
    else:
        FAILURES += 1
        extra = f" ({detail})" if detail else ""
        print(f"FAIL: {msg}{extra}", file=sys.stderr)


def http(method, url, body=None, headers=None, timeout=120):
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        else:
            data = body.encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8", "replace")


def http_json(method, url, body=None, headers=None, timeout=120):
    status, hdrs, text = http(method, url, body=body, headers=headers, timeout=timeout)
    try:
        return status, json.loads(text)
    except json.JSONDecodeError:
        return status, {"_raw": text}


def sse_chat(base, payload, timeout=120):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    text_parts = []
    finish = None
    usage = None
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if choices[0].get("finish_reason"):
                    finish = choices[0]["finish_reason"]
    return ctype, "".join(text_parts), finish, usage, saw_done


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(base, proc, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            status, body = http_json("GET", base + "/health", timeout=3)
            if status == 200 and body.get("status") == "ok":
                return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=os.path.join(ROOT, "build/bin/agserve-server"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models/qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    ap.add_argument("--console", default=os.path.join(ROOT, "apps/console/dist"))
    ap.add_argument("--device", default=os.environ.get("AGSERVE_TEST_DEVICE", "auto"),
                    help="inference device spec (default: auto -> first non-CPU GPU; "
                         "override with e.g. cuda:0, hip:0, cpu)")
    args = ap.parse_args()

    if not os.path.exists(args.server):
        print(f"SKIP: server binary not found: {args.server}")
        return 0
    if not os.path.exists(args.model):
        print(f"SKIP: model not found: {args.model}")
        return 0

    model_id = os.path.splitext(os.path.basename(args.model))[0]
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        args.server,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model", args.model,
        "--model-id", model_id,
        "--device", args.device,
        "--context", "512",
        "--kv-blocks", "48",
        "--kv-block-size", "16",
        "--max-sequences", "4",
        "--max-batch-tokens", "96",
        "--models-dir", os.path.dirname(args.model),
    ]
    print("starting:", " ".join(cmd))
    print(f"device: {args.device}")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    logs = []
    try:
        if not wait_ready(base, proc):
            print("FAIL: server did not become ready", file=sys.stderr)
            return 1

        # --- health & models -------------------------------------------------
        status, body = http_json("GET", base + "/health")
        check(status == 200 and body.get("status") == "ok", "health endpoint ok")
        check(body.get("models_loaded") == 1 and model_id in (body.get("models") or []),
              "health reports loaded model", str(body))

        status, body = http_json("GET", base + "/v1/models")
        ids = [m.get("id") for m in (body.get("data") or [])]
        check(status == 200 and model_id in ids, "OpenAI /v1/models lists model", str(ids))

        status, body = http_json("GET", base + "/api/tags")
        names = [m.get("name") for m in (body.get("models") or [])]
        check(status == 200 and any(n == model_id or (n or "").startswith(model_id) for n in names),
              "Ollama /api/tags lists model", str(names))

        # --- static console --------------------------------------------------
        status, hdrs, html = http("GET", base + "/")
        check(status == 200 and "text/html" in hdrs.get("Content-Type", "") and "agServe" in html,
              "GET / serves console HTML")
        status, hdrs, spa = http("GET", base + "/system")
        check(status == 200 and "text/html" in hdrs.get("Content-Type", ""),
              "SPA fallback serves HTML for client routes")
        if os.path.exists(os.path.join(args.console, "index.html")):
            assets_dir = os.path.join(args.console, "assets")
            js = None
            if os.path.isdir(assets_dir):
                for name in sorted(os.listdir(assets_dir)):
                    if name.endswith(".js"):
                        js = name
                        break
            if js:
                status, hdrs, _ = http("GET", base + f"/assets/{js}")
                check(status == 200 and "javascript" in hdrs.get("Content-Type", ""),
                      "static JS asset served with correct MIME", str(hdrs))
        else:
            print("  note: console dist not built; placeholder page verified")

        # --- OpenAI non-stream + determinism --------------------------------
        chat_payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "1+1=? Answer with the number only."}],
            "max_tokens": 8,
            "temperature": 0,
        }
        status, first = http_json("POST", base + "/v1/chat/completions", chat_payload)
        content1 = (((first.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        check(status == 200 and content1.strip() != "", "OpenAI chat returns content", str(first)[:300])
        usage = first.get("usage") or {}
        check(usage.get("prompt_tokens", 0) > 0 and usage.get("completion_tokens", 0) > 0,
              "OpenAI chat returns token usage", str(usage))
        status, second = http_json("POST", base + "/v1/chat/completions", chat_payload)
        content2 = (((second.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        check(content1 == content2, "greedy OpenAI chat is deterministic", f"{content1!r} != {content2!r}")

        # --- OpenAI SSE stream ------------------------------------------------
        stream_payload = dict(chat_payload, stream=True, stream_options={"include_usage": True})
        ctype, streamed, finish, s_usage, saw_done = sse_chat(base, stream_payload)
        check("text/event-stream" in ctype, "OpenAI stream uses SSE content type", ctype)
        check(streamed == content1, "streamed deltas match non-stream content",
              f"{streamed!r} vs {content1!r}")
        check(saw_done and finish is not None, "OpenAI stream terminates with finish_reason and [DONE]")
        check(bool(s_usage and s_usage.get("completion_tokens", 0) > 0),
              "stream_options.include_usage returns usage chunk", str(s_usage))

        # --- Anthropic --------------------------------------------------------
        status, anth = http_json("POST", base + "/v1/messages", {
            "model": model_id,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "Say hi."}],
        }, headers={"anthropic-version": "2023-06-01"})
        blocks = anth.get("content") or []
        check(status == 200 and anth.get("type") == "message" and blocks and blocks[0].get("type") == "text"
              and blocks[0].get("text", "").strip() != "", "Anthropic /v1/messages returns text block",
              str(anth)[:300])
        check((anth.get("usage") or {}).get("input_tokens", 0) > 0, "Anthropic returns usage")
        status, cnt = http_json("POST", base + "/v1/messages/count_tokens", {
            "model": model_id,
            "messages": [{"role": "user", "content": "hello world"}],
        }, headers={"anthropic-version": "2023-06-01"})
        check(status == 200 and cnt.get("input_tokens", 0) > 0, "Anthropic count_tokens works", str(cnt))

        # --- Ollama -----------------------------------------------------------
        status, gen = http_json("POST", base + "/api/generate", {
            "model": model_id,
            "prompt": "The sky is",
            "stream": False,
            "options": {"num_predict": 6, "temperature": 0},
        })
        check(status == 200 and isinstance(gen.get("response"), str) and gen.get("done") is True,
              "Ollama /api/generate non-stream works", str(gen)[:300])
        status, ochat = http_json("POST", base + "/api/chat", {
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "options": {"num_predict": 4, "temperature": 0},
        })
        msg = ochat.get("message") or {}
        check(status == 200 and msg.get("role") == "assistant" and isinstance(msg.get("content"), str),
              "Ollama /api/chat non-stream works", str(ochat)[:300])

        # --- admin & metrics --------------------------------------------------
        status, ov = http_json("GET", base + "/api/admin/overview")
        check(status == 200 and ov.get("service", {}).get("name") == "agServe", "admin overview works")
        mods = [m.get("name") for m in (ov.get("modules") or [])]
        expected_mods = {"attention", "dflash2", "embedding", "elementwise", "feed_forward",
                         "gemm", "rmsnorm", "rope", "hyper_connection", "gated_deltanet",
                         "sparse_attention", "mixture_of_experts", "per_layer_embedding", "vision"}
        check(len(mods) == len(expected_mods) and expected_mods.issubset(set(mods)),
              "overview lists 14 registered compute modules", str(mods))
        check((ov.get("kv_cache") or {}).get("blocks") == 48, "overview reports paged KV configuration",
              str(ov.get("kv_cache")))
        req_stats = ov.get("requests") or {}
        check(req_stats.get("completed", 0) >= 6, "overview counts completed requests",
              str(req_stats))
        check(len(ov.get("history") or []) >= 1, "overview includes metrics history samples")

        status, mlist = http_json("GET", base + "/api/admin/models")
        minfo = ((mlist.get("models") or [{}])[0].get("info") or {})
        check(status == 200 and all(k in minfo for k in
              ("draft", "spec_tokens", "dflash2_pack", "draft_conf", "vision_mmproj",
               "ple_device", "cold_device", "hot_cold_experts")),
              "admin models info exposes per-model runtime options", str(minfo)[:300])
        if args.device != "cpu":
            devs = minfo.get("devices") or []
            check(any((d.get("kind") or "") != "cpu" for d in devs),
                  "test server is running on a GPU device", str(devs))

        status, rq = http_json("GET", base + "/api/admin/requests?limit=20")
        check(status == 200 and len(rq.get("recent") or []) >= 6, "admin requests records history")
        check(all(r.get("status") == "ok" for r in (rq.get("recent") or [])),
              "recorded requests have ok status")
        apis = {r.get("api") for r in (rq.get("recent") or [])}
        check({"openai.chat", "anthropic.messages", "ollama.generate", "ollama.chat"} <= apis,
              "metrics label requests by API family", str(apis))

        status, _, txt = http("GET", base + "/metrics")
        check(status == 200 and "agserve_requests_completed_total" in txt and
              "agserve_model_kv_blocks_total" in txt, "Prometheus metrics exposed")

        # --- concurrent requests ---------------------------------------------
        before = (http_json("GET", base + "/api/admin/overview")[1].get("requests") or {}).get("completed", 0)
        prompts = [
            {"role": "user", "content": "Name one color."},
            {"role": "user", "content": "Name one animal."},
            {"role": "user", "content": "Name one city."},
        ]

        def one(p):
            return http_json("POST", base + "/v1/chat/completions", {
                "model": model_id, "messages": [p], "max_tokens": 6, "temperature": 0,
            }, timeout=120)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(one, prompts))
        check(all(st == 200 and (((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip() != ""
                  for st, body in results), "three concurrent requests all succeed")
        after = (http_json("GET", base + "/api/admin/overview")[1].get("requests") or {}).get("completed", 0)
        check(after - before == 3, "concurrent requests are counted", f"{before} -> {after}")
        status, rq = http_json("GET", base + "/api/admin/requests?limit=20")
        check(not (rq.get("active") or []), "no active requests remain after completion")

        # --- errors -----------------------------------------------------------
        status, err = http_json("POST", base + "/v1/chat/completions", {
            "model": "no-such-model", "messages": [{"role": "user", "content": "hi"}],
        })
        check(status in (400, 404) and "error" in err, "unknown model yields OpenAI error object", str(err))
        status, err = http_json("GET", base + "/v1/nope")
        check(status == 404 and "error" in err, "unknown API path yields 404 error")
        model_abs = os.path.abspath(args.model)
        status, err = http_json("POST", base + "/api/admin/models/load", {
            "path": model_abs, "id": "bad-draft", "draft": "bogus",
        })
        check(status == 400 and "invalid draft" in str(err), "load rejects invalid draft mode", str(err))
        status, err = http_json("POST", base + "/api/admin/models/load", {
            "path": model_abs, "id": "bad-df2", "draft": "dflash2",
        })
        check(status == 400 and "dflash2_pack" in str(err),
              "load rejects dflash2 without pack", str(err))
        status, err = http_json("POST", base + "/api/admin/models/load", {
            "path": model_abs, "id": "bad-spec", "spec": 99,
        })
        check(status == 400 and "spec_tokens" in str(err), "load rejects out-of-range spec", str(err))
    finally:
        try:
            proc.send_signal(signal.SIGTERM)
            try:
                out, _ = proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate(timeout=5)
            logs.append(out or "")
        except Exception:
            pass

    if FAILURES == 0:
        print("PASS")
        return 0
    print(f"FAILED: {FAILURES} checks", file=sys.stderr)
    if logs:
        print("--- server log tail ---", file=sys.stderr)
        print("\n".join(logs[-1].splitlines()[-30:]), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
