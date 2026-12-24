"""Manage the local Streamlit process started by this checkout only."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser

import psutil

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".cache" / "server.json"
LOG = STATE.with_suffix(".log")
HOST, PORT = "127.0.0.1", 8501
URL = f"http://{HOST}:{PORT}"
ARGS = [
    "-m",
    "streamlit",
    "run",
    str(ROOT / "app.py"),
    f"--server.address={HOST}",
    f"--server.port={PORT}",
    "--server.headless=true",
    "--server.fileWatcherType=none",
    "--browser.gatherUsageStats=false",
]


def managed():
    try:
        saved = json.loads(STATE.read_text("utf8"))
        process = psutil.Process(saved["pid"])
        if (
            process.create_time() == saved["created"]
            and process.cmdline()[1:] == ARGS
            and Path(process.cwd()).resolve() == ROOT
        ):
            return process
    except (OSError, psutil.Error, ValueError, TypeError, KeyError):
        pass
    return None


def healthy():
    try:
        with build_opener(ProxyHandler({})).open(
            URL + "/_stcore/health", timeout=1
        ) as response:
            return response.read() == b"ok"
    except OSError:
        return False


def listening(process):
    return any(
        c.status == psutil.CONN_LISTEN and c.laddr.ip == HOST and c.laddr.port == PORT
        for c in process.net_connections(kind="tcp")
    )


def start():
    process = managed()
    if process:
        if listening(process) and healthy():
            return
        raise SystemExit("服务尚未就绪，请先运行停止脚本。")
    with socket.socket() as probe:
        try:
            probe.bind((HOST, PORT))
        except OSError:
            raise SystemExit("8501 端口被其他程序占用，未操作该程序。")
    STATE.parent.mkdir(exist_ok=True)
    with LOG.open("ab") as log:
        child = subprocess.Popen(
            [sys.executable, *ARGS],
            cwd=ROOT,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    try:
        parent = psutil.Process(child.pid)
        for _ in range(80):
            if child.poll() is not None:
                break
            if healthy():
                # Windows venv may spawn a second Python process to run Streamlit.
                for process in [parent, *parent.children(recursive=True)]:
                    if process.cmdline()[1:] == ARGS and listening(process):
                        STATE.write_text(
                            json.dumps(
                                dict(pid=process.pid, created=process.create_time())
                            ),
                            "utf8",
                        )
                        return
            time.sleep(0.25)
    except psutil.NoSuchProcess:
        pass
    if child.poll() is None:
        for proc in parent.children(recursive=True):
            if proc.cmdline()[1:] == ARGS:
                proc.terminate()
        child.terminate()
    raise SystemExit("服务启动失败，请查看 .cache/server.log")


def stop():
    process = managed()
    if not process:
        print("本目录没有由脚本启动的服务。")
        return
    process.terminate()
    process.wait(timeout=10)
    STATE.unlink(missing_ok=True)
    print("RecipeRAG 已停止。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["start", "stop"])
    args = parser.parse_args()
    if args.command == "start":
        start()
        print(URL)
        if not os.environ.get("RECIPERAG_NO_BROWSER"):
            webbrowser.open(URL)
    else:
        stop()
