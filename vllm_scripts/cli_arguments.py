"""Parse externally supplied option strings into argument tokens."""

import json
import re


def split_options(options):
    """Split option text while preserving JSON objects and arrays as single arguments."""
    args = []
    decoder = json.JSONDecoder()
    text = options.lstrip()
    while text:
        if text[0] in "[{":
            try:
                _, end = decoder.raw_decode(text)
            except json.JSONDecodeError:
                pass
            else:
                if end == len(text) or text[end].isspace():
                    args.append(text[:end])
                    text = text[end:].lstrip()
                    continue
        match = re.match(r"\S+", text)
        args.append(match[0])
        text = text[match.end():].lstrip()
    return args


SERVE_ARGS = "VLLM_SCRIPTS_SERVE_ARGS"


def serve_options(env):
    if SERVE_ARGS in env:
        return json.loads(env[SERVE_ARGS])
    return split_options(env.get("VLLM_OPTIONAL_ARGS", ""))


def set_serve_options(env, args):
    env[SERVE_ARGS] = json.dumps(args, ensure_ascii=False)
