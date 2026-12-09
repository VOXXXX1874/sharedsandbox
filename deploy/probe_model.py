"""Check the model API before running the scheduler experiment."""

import ast
import json
import os
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener

from sharedsandbox.processes import atomic_json


directory = Path(os.environ.get("MODEL_RUNTIME_DIR", str(Path(os.environ["PROJECT_ROOT"]) / "runtime/model")))
opener = build_opener(ProxyHandler({}))
url = f"http://127.0.0.1:{os.environ['MODEL_PORT']}"
deadline = time.monotonic() + int(os.environ.get("MODEL_PROBE_TIMEOUT_SECONDS", "900"))
while True:
    try:
        with opener.open(url + "/health", timeout=5) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    if time.monotonic() >= deadline:
        raise TimeoutError("model service did not become healthy")
    time.sleep(5)
token = (directory / "token").read_text().strip()
prompts = ["What is 17 + 25? Give only the integer.",
           "Write a Python function square(value) returning value * value. Output only Python source, without markdown.",
           'Return a JSON object with keys name (a string) and capacity (integer 2).']
records = []
for index, prompt in enumerate(prompts):
    payload = {"model": os.environ["MODEL_NAME"], "messages": [{"role": "user", "content": prompt}],
               "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if index == 2:
        payload["response_format"] = {"type": "json_object"}
    request = Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    with opener.open(request, timeout=120) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if choice["finish_reason"] != "stop":
        raise RuntimeError("model probe did not finish normally")
    content = choice["message"]["content"].strip()
    if index == 0 and content != "42":
        raise RuntimeError(f"arithmetic probe failed: {content}")
    if index == 1:
        tree = ast.parse(content)
        if not any(isinstance(node, ast.FunctionDef) and node.name == "square" for node in tree.body):
            raise RuntimeError("Python syntax probe failed")
    if index == 2:
        value = json.loads(content)
        if not isinstance(value.get("name"), str) or type(value.get("capacity")) is not int or value["capacity"] != 2:
            raise RuntimeError("structured-output probe failed")
    records.append({"prompt": prompt, "choice": choice, "usage": result.get("usage"), "passed": True})
atomic_json(directory / "probes.json", records)
print("PASS: arithmetic, Python syntax and structured-output probes")
