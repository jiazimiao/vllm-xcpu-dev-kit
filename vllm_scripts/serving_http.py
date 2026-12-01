"""HTTP requests used by serving launchers and benchmarks."""

import json
from urllib.request import Request, urlopen


def api_json(port, path, payload=None, timeout=None):
    request = Request(f"http://127.0.0.1:{port}/{path}", data=payload,
                      headers={"Content-Type": "application/json", "Authorization": "Bearer empty"})
    with urlopen(request, timeout=timeout or (10 if payload is None else 300)) as response:
        raw = response.read()
    return json.loads(raw) if raw.strip() else None


def chat_completion(env, timeout=None):
    payload = json.dumps({
        "model": env["USER_VLLM_MODEL"],
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "请用一段话简单介绍一下量子计算。"},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 16,
        "temperature": 0.7,
    }).encode()
    response = api_json(env["USER_VLLM_PORT"], "v1/chat/completions", payload, timeout=timeout)
    print(json.dumps(response, ensure_ascii=False))
    return response
