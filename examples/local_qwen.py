"""Run after 'python -m pip install .'. Default to a network-free preview."""

import argparse
import json
from pathlib import Path

from forkfem import Lab, qwen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".forkfem"))
    parser.add_argument("--lang", choices=["en", "zh"], default="en")
    parser.add_argument("--model", choices=qwen.MODELS, default=qwen.DEFAULT_MODEL)
    parser.add_argument("--send", action="store_true", help="Contact a local Ollama server")
    parser.add_argument("ids", nargs="*", help="No IDs for the recording, or one or two job IDs")
    args = parser.parse_args()

    # Recheck the local files before computing the allowlisted metrics.
    measurements = qwen.summary(Lab(args.root), args.ids)
    body = qwen.request_body(measurements, args.model, args.lang)
    print(json.dumps(body, ensure_ascii=False, indent=2))
    if args.send:
        print(qwen.ask(body))


if __name__ == "__main__":
    main()
