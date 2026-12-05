from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / 'src'
_EXPERIMENT_DIRS = (
    _REPO_ROOT / 'experiments' / 'pipeline',
    _REPO_ROOT / 'experiments' / 'rotation',
    _REPO_ROOT / 'experiments' / 'rotation' / 'temporal',
    _REPO_ROOT / 'experiments' / 'finetuning',
    _REPO_ROOT / 'experiments' / 'mapping',
    _REPO_ROOT / 'experiments' / 'evaluation',
)
for _path in (_REPO_ROOT, _SRC_ROOT, *_EXPERIMENT_DIRS):
    if str(_path) not in _sys.path:
        _sys.path.insert(0, str(_path))

"""Run one Python snippet in a fresh Ahmed CUDA Jupyter kernel."""

import sys
import argparse

from jupyter_client import KernelManager


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--connection-file", type=str, default=None)
    parser.add_argument("--shutdown", action="store_true")
    args = parser.parse_args()
    code = sys.stdin.read()
    manager = None
    if args.connection_file:
        from jupyter_client import BlockingKernelClient

        client = BlockingKernelClient()
        client.load_connection_file(args.connection_file)
        client.start_channels()
    else:
        manager = KernelManager(kernel_name="ahmed-cuda")
        manager.start_kernel()
        client = manager.client()
        client.start_channels()
    try:
        client.wait_for_ready(timeout=120)
        message_id = client.execute(code)
        while True:
            message = client.get_iopub_msg(timeout=300)
            if message["parent_header"].get("msg_id") != message_id:
                continue
            content = message["content"]
            message_type = message["msg_type"]
            if message_type == "stream":
                print(content["text"], end="", flush=True)
            elif message_type == "execute_result":
                data = content.get("data", {})
                print(data.get("text/plain", ""), flush=True)
            elif message_type == "error":
                print("\n".join(content.get("traceback", [])), file=sys.stderr, flush=True)
                raise SystemExit(1)
            elif message_type == "status" and content.get("execution_state") == "idle":
                break
    finally:
        client.stop_channels()
        if manager is not None and args.shutdown:
            manager.shutdown_kernel(now=True)


if __name__ == "__main__":
    main()
