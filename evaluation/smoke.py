"""Check the local llama.cpp API with a synthetic, corrected fact."""

import argparse
import json
import time
import urllib.request


def run(port, *, messages=None, expected="BRAVO", max_tokens=24):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    with client.open(base + "/props", timeout=10) as response:
        props = json.load(response)
    with client.open(base + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]

    payload = {
        "model": model,
        "messages": messages if messages is not None else [
            {"role": "user", "content": "這次會議的代號是 ALPHA。"},
            {"role": "assistant", "content": "已記下會議代號 ALPHA。"},
            {"role": "user", "content": "更正，已改為 BRAVO。現在的代號是什麼？只輸出代號。"},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "stream": True,
    }
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = None
    answer = ""
    timings = {}
    start = time.monotonic()
    with client.open(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("timings"):
                timings = event["timings"]
            for choice in event.get("choices", []):
                piece = choice["delta"].get("content") or ""
                if piece and first is None:
                    first = round(time.monotonic() - start, 3)
                answer += piece
    if not answer.strip():
        raise RuntimeError("No text returned by the model")
    return {
        "model": model,
        "weights": props.get("model_path", "").split("/")[-1],
        "context": props["default_generation_settings"]["n_ctx"],
        "answer": answer,
        "exact_match": answer.strip() == expected,
        "first_text_s": first,
        "total_s": round(time.monotonic() - start, 3),
        "prompt_tokens": timings.get("prompt_n"),
        "tokens_per_second": timings.get("predicted_per_second"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    print(json.dumps(run(args.port), ensure_ascii=False, indent=2))
