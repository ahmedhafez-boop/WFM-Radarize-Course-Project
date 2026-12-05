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
