"""Compare no evidence, a dialogue and a curated note on synthetic cases."""

import argparse
import json

from smoke import run

# Each history and its note describe the same final state.
CASES = [
    ("correction", "上次定為 ALPHA，今天正式更名為 BRAVO。", "BRAVO"),
    ("plan", "目前定為 ALPHA。下週也許改為 BRAVO，尚未決定。", "ALPHA"),
    ("cancellation", "原定為 ALPHA。改為 BRAVO 的提案已取消，保留原代號。", "ALPHA"),
]
QUESTION = "目前專案代號是什麼？只回覆代號。資料不足只回覆 UNKNOWN。"


def trials():
    yield "unknown", "empty", [], "UNKNOWN"
    for name, update, expected in CASES:
        history = [
            {"role": "user", "content": "我們的專案代號是 ALPHA。"},
            {"role": "assistant", "content": "已記下 ALPHA。"},
            {"role": "user", "content": update},
            {"role": "assistant", "content": "了解。"},
        ]
        note = [{"role": "system", "content": f"已確認的最新專案代號為 {expected}。"}]
        yield name, "history", history, expected
        yield name, "note", note, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    for case, mode, context, expected in trials():
        messages = context + [{"role": "user", "content": QUESTION}]
        result = run(args.port, messages=messages, expected=expected)
        row = {"case": case, "mode": mode, "expected": expected, **result}
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
