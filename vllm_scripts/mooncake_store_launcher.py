#!/usr/bin/env python3
"""Configure or launch a standalone Mooncake Store."""

import argparse
import json
import os
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["config", "master", "client", "env", "help"], nargs="?", default="help")
    args = parser.parse_args()
    if args.command == "help":
        parser.print_help()
        return 0

    def get(name, default=""):
        return os.environ.get(f"MOONCAKE_{name}") or str(default)

    root = Path(get("STORE_ROOT", ROOT / "logs/mooncake_store"))
    config_path = Path(get("STORE_CONFIG", root / "mooncake_config.json"))
    host = get("MASTER_HOST", "127.0.0.1")
    master_port, client_port = get("MASTER_PORT", 50051), get("CLIENT_PORT", 50053)
    master_address = f"{host}:{master_port}"
    metadata = get("METADATA_SERVER", "P2PHANDSHAKE")
    protocol = get("STORE_PROTOCOL", "tcp")
    device = get("STORE_DEVICE_NAME")
    offload = get("STORE_ENABLE_OFFLOAD").lower() in {"1", "true", "yes", "on"}
    if args.command in {"config", "env"}:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps({
            "mode": "standalone-store", "metadata_server": metadata, "master_server_address": master_address,
            "global_segment_size": 0, "local_buffer_size": get("REQUESTER_LOCAL_BUFFER_SIZE", "4GB"),
            "protocol": protocol, "device_name": device, "enable_offload": offload,
        }, indent=2) + "\n")
        if args.command == "env":
            print(f"export MOONCAKE_CONFIG_PATH={shlex.quote(str(config_path))}")
            print(f"export MOONCAKE_PREFERRED_SEGMENT={shlex.quote(f'{host}:{client_port}')}")
        else:
            print(config_path)
        return 0

    offload_arg = f"--enable_offload={str(offload).lower()}"
    build = Path(get("BUILD_DIR", ROOT.parent / "deps/Mooncake/build")) / "mooncake-store/src"
    binary = get(f"{args.command.upper()}_BIN", build / f"mooncake_{args.command}")
    if not os.access(binary, os.X_OK):
        parser.exit(1, f"Cannot execute {binary}\n")
    env = os.environ.copy()
    if args.command == "master":
        cmd = [binary, "--rpc_address=" + get("MASTER_BIND", "0.0.0.0"),
               f"--rpc_port={master_port}", offload_arg]
    else:
        ssd = Path(get("STORE_SSD_PATH", root / "ssd"))
        ssd.mkdir(parents=True, exist_ok=True)
        env.update(MOONCAKE_OFFLOAD_FILE_STORAGE_PATH=str(ssd),
                   MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=get("OFFLOAD_STORAGE_BACKEND_DESCRIPTOR", "bucket_storage_backend"))
        cmd = [binary, "--host=" + get("CLIENT_HOST", "0.0.0.0"), f"--port={client_port}",
               f"--master_server_address={master_address}", f"--metadata_server={metadata}",
               "--global_segment_size=" + get("OWNER_GLOBAL_SEGMENT_SIZE", "64 GB"),
               f"--protocol={protocol}", f"--device_names={device}", offload_arg]
    os.execvpe(binary, cmd, env)


if __name__ == "__main__":
    raise SystemExit(main())
