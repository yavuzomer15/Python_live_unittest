#!/usr/bin/env python3
import os, sys, json, requests, re, subprocess, shlex, pathlib, time
from typing import List, Dict, Any, Optional

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://192.168.8.179:11434")
MODEL = os.environ.get("SCOUT_MODEL", "llama4:scout")  # değiştirilebilir

SESSION_SYSTEM_PROMPT = """You are Llama4:Scout, a software test assistant.
- You can ask for tools using the following XML-like markup on a single line:
  <TOOL name="shell">SHELL_COMMAND</TOOL>
  <TOOL name="pytest"></TOOL>
  <TOOL name="list_dir" path="RELATIVE_DIR"></TOOL>
  <TOOL name="read_file" path="RELATIVE_PATH"></TOOL>
  <TOOL name="write_file" path="RELATIVE_PATH">FILE_CONTENT</TOOL>
- Only use these tags when you truly need them. Keep code blocks minimal.
- When creating unit tests, prefer pytest, aim for deterministic tests, and write small, focused test functions.
- After each tool result, continue your reasoning and next action."""

# ---- Basit tool yürütücüler ----
def run_shell(cmd: str, cwd: str = ".") -> str:
    try:
        proc = subprocess.run(
            cmd, shell=True, cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300
        )
        return proc.stdout
    except Exception as e:
        return f"[shell-error] {e}"

def run_pytest(cwd: str = ".") -> str:
    return run_shell("pytest -q", cwd=cwd)

def list_dir(path: str) -> str:
    try:
        p = pathlib.Path(path)
        if not p.exists():
            return f"[list_dir] '{path}' not found."
        items = []
        for child in sorted(p.iterdir()):
            t = "dir" if child.is_dir() else "file"
            items.append(f"{t}\t{child.name}")
        return "PATH: " + str(p.resolve()) + "\n" + "\n".join(items)
    except Exception as e:
        return f"[list_dir-error] {e}"

def read_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        # Büyük dosyalarda kes
        if len(content) > 40000:
            return "[read_file] File too large, first 40k chars:\n" + content[:40000]
        return content
    except Exception as e:
        return f"[read_file-error] {e}"
   
def write_file(path: str, content: str) -> str:
    try:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        return f"[write_file] Wrote {len(content)} chars to {p}."
    except Exception as e:
        return f"[write_file-error] {e}"

TOOL_PATTERN = re.compile(
    r'<TOOL\s+name="(?P<name>\w+)"(?:\s+path="(?P<path>[^"]*)")?\s*>(?P<body>.*?)</TOOL>|<TOOL\s+name="(?P<name2>\w+)"\s*/?>',
    re.DOTALL
)

def detect_tools(text: str) -> List[Dict[str, Any]]:
    tools = []
    for m in TOOL_PATTERN.finditer(text):
        name = m.group("name") or m.group("name2")
        path = m.group("path")
        body = (m.group("body") or "").strip()
        tools.append({"name": name, "path": path, "body": body})
    return tools

# ---- Ollama chat stream ----
def ollama_chat_stream(messages: List[Dict[str, str]], options: Optional[Dict[str, Any]]=None):
    url = f"{OLLAMA_HOST}/api/chat"
    payload = {"model": MODEL, "messages": messages, "stream": True}
    if options:
        payload["options"] = options
    with requests.post(url, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield data

def ask_model(messages: List[Dict[str, str]], options: Optional[Dict[str, Any]]=None) -> str:
    sys.stdout.flush()
    assistant_out = []
    for chunk in ollama_chat_stream(messages, options=options):
        if "message" in chunk and "content" in chunk["message"]:
            delta = chunk["message"]["content"]
            assistant_out.append(delta)
            # canlı yazdır
            print(delta, end="", flush=True)
        if chunk.get("done"):
            print()  # satır sonu
    return "".join(assistant_out)

def tool_dispatch(tool):
    name = (tool.get("name") or "").lower()
    path = tool.get("path")
    body = tool.get("body") or ""

    if name == "shell":
        return run_shell(body)
    if name == "pytest":
        return run_pytest()
    if name == "list_dir":
        return list_dir(path or ".")
    if name == "read_file":
        return read_file(path or "")
    if name == "write_file":
        return write_file(path or "", body)
    return f"[tool-error] Unknown tool '{name}'."

def main():
    print(f"[+] Connecting to {OLLAMA_HOST} using model '{MODEL}'")
    print("[?] Çıkış: Ctrl+C. Tool çağrıları için <TOOL ...> etiketlerini kullanabilirsin.\n")

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SESSION_SYSTEM_PROMPT}
    ]

    # başlangıç seçenekleri (isteğe göre)
    options = {
        "temperature": 0.2,
        "num_ctx": 4096
    }

    while True:
        try:
            user = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[bye]")
            break

        if not user:
            continue

        messages.append({"role": "user", "content": user})

        # 1) Modelden akışlı cevap al
        print("\nScout>", end=" ", flush=True)
        answer = ask_model(messages, options=options)
        messages.append({"role": "assistant", "content": answer})

        # 2) Cevapta tool var mı? Hepsini sırayla çalıştır, sonuçları modele ver
        tools = detect_tools(answer)
        for i, t in enumerate(tools, 1):
            print(f"\n[tool #{i}] {t['name']} çalışıyor...", flush=True)
            result = tool_dispatch(t)
            print(result[:2000] + ("..." if len(result) > 2000 else ""))  # ekrana kısaltılmış yaz
            tool_feedback = (
                f"Tool '{t['name']}' result for path='{t.get('path') or ''}':\n"
                f"{result}"
            )
            messages.append({"role": "user", "content": tool_feedback})

            # Sonucu verdikten sonra modelin bir sonraki adımını iste
            print("\nScout>", end=" ", flush=True)
            follow = ask_model(messages, options=options)
            messages.append({"role": "assistant", "content": follow})

if __name__ == "__main__":
    main()
