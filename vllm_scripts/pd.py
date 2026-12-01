"""Prepare prefill, decode, and router launches for Mooncake P/D serving."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from cli_arguments import serve_options, set_serve_options, split_options
from serving import reserve_ports


@dataclass
class Replica:
    name: str
    env: dict[str, str]
    commands: list[list[str]]
    hosts: list[str]

    @property
    def port(self):
        return int(self.env["USER_VLLM_PORT"])


@dataclass
class PDPlan:
    replicas: list[Replica]
    router_port: int
    router_command: list[str]

    def describe(self):
        return {
            "router_port": self.router_port,
            "router": self.router_command,
            "roles": {
                replica.name: {"port": replica.port, "commands": replica.commands}
                for replica in self.replicas
            },
        }


def plan_pd(env, launcher, root, *, make_role_commands, model_env, port_free, dry_run=False):
    def setting(name, default=""):
        return env.get(f"USER_VLLM_PD_{name}") or str(default)

    reserved = set()
    available = (lambda port: True) if dry_run else port_free

    def reserve(start, count=1):
        port = reserve_ports(range(max(1, int(start)), 65537 - count), count, reserved, available)
        if port is None:
            raise ValueError(f"No free P/D port range of size {count} from {start}")
        return port

    backend = setting("KV_BACKEND", "mooncake")
    if backend not in {"mooncake", "mooncake_multi"}:
        raise ValueError(f"Unsupported P/D KV backend: {backend}")
    store = setting("MOONCAKE_CONFIG_PATH", env.get("MOONCAKE_CONFIG_PATH", ""))
    if backend == "mooncake_multi" and not dry_run:
        if not store or not Path(store).is_file():
            raise ValueError("mooncake_multi requires MOONCAKE_CONFIG_PATH")
        store = str(Path(store).resolve())

    prefill_count = int(setting("PREFILL_COUNT", 1))
    decode_count = int(setting("DECODE_COUNT", 1))
    if min(prefill_count, decode_count) < 1:
        raise ValueError("P/D prefill and decode counts must be positive")
    http = int(env["USER_VLLM_PORT"])
    rpc = int(env.get("USER_VLLM_DATA_PARALLEL_RPC_PORT") or 13345)
    router_port = reserve(setting("ROUTER_PORT", setting("PROXY_PORT", http)))
    replicas = []
    downstream = []
    for role, count, bases in [
        ("prefill", prefill_count, (http + 100, rpc + 1000, 16555, 29888)),
        ("decode", decode_count, (http + (prefill_count + 1) * 100, rpc + (prefill_count + 1) * 1000,
                                  16555 + prefill_count * 1000, 29888 + prefill_count * 1000)),
    ]:
        for index in range(count):
            name = f"{role}{index}"
            directory = root / name
            role_env = model_env(setting(f"{role.upper()}_PRESET"), directory)
            prefill = role == "prefill"
            ports = {}
            width = int(role_env.get("USER_VLLM_MPI_SIZE") or
                        int(role_env["USER_VLLM_DATA_PARALLEL_SIZE"]) * int(role_env["USER_VLLM_MPC_SIZE"])) + 4
            for key, suffix, base in zip(
                ("USER_VLLM_PORT", "USER_VLLM_DATA_PARALLEL_RPC_PORT",
                 "VLLM_MPI_COORD_PORT", "VLLM_MP_RPC_READY_PORT_BASE"),
                ("PORT", "RPC_PORT", "COORD_PORT", "READY_PORT_BASE"), bases,
            ):
                start = setting(f"{role.upper()}_{suffix}", base) if not index else base + index * 100
                ports[key] = reserve(start, width if suffix == "READY_PORT_BASE" else 1)
            role_env.update(ports, VLLM_RUN_LOG_DIR=str(directory / "logs"),
                            VLLM_SCRIPTS_CONFIG_RESOLVED="1")
            for key in tuple(role_env):
                if key.startswith("RUN_VLLM_EFFECTIVE_"):
                    del role_env[key]
            if prefill:
                requested = 18998 + index * 100 if index else setting("PREFILL_BOOTSTRAP_PORT", 18998)
                role_env["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = reserve(requested)
            kv_role = "kv_producer" if prefill else "kv_consumer"
            protocol = setting("MOONCAKE_PROTOCOL", "tcp")
            extra = {"mooncake_protocol": protocol, "num_workers": int(setting("MOONCAKE_NUM_WORKERS", 4))}
            if device := setting("MOONCAKE_DEVICE_NAME"):
                extra["device_name"] = device
            connector = {"kv_connector": "MooncakeConnector", "kv_role": kv_role,
                         "kv_connector_extra_config": extra}
            if backend == "mooncake_multi":
                extra = {"load_async": True}
                if prefill:
                    extra["lookup_async"] = json.loads(setting("STORE_LOOKUP_ASYNC", "true"))
                else:
                    extra["save_decode_cache"] = json.loads(setting("SAVE_DECODE_CACHE", "true"))
                store_connector = {"kv_connector": "MooncakeStoreConnector",
                                   "kv_role": "kv_both" if prefill else "kv_consumer",
                                   "kv_connector_extra_config": extra}
                connector = {"kv_connector": "MultiConnector", "kv_role": kv_role,
                             "kv_connector_extra_config": {"connectors": [connector, store_connector]}}
                role_env.update(MOONCAKE_CONFIG_PATH=store, PYTHONHASHSEED=env.get("PYTHONHASHSEED") or "0")
            role_env["MOONCAKE_PROTOCOL"] = protocol
            set_serve_options(role_env, [
                *serve_options(role_env),
                "--kv-transfer-config", json.dumps(connector, separators=(",", ":")),
                "--no-disable-hybrid-kv-cache-manager",
            ])
            url = f'http://127.0.0.1:{ports["USER_VLLM_PORT"]}'
            downstream.extend([f"--{role}", url])
            if prefill:
                downstream.append(role_env["VLLM_MOONCAKE_BOOTSTRAP_PORT"])
            commands, hosts = make_role_commands(role_env, launcher)
            replicas.append(Replica(name, role_env, commands, hosts))

    candidate = env.get("VLLM_ROUTER_BIN") or "vllm-router"
    router = shutil.which(candidate, path=env.get("PATH")) or candidate
    cmd = [router, "--host", setting("ROUTER_HOST", "127.0.0.1"), "--port", router_port,
           "--vllm-pd-disaggregation", "--kv-connector", "mooncake",
           "--policy", setting("ROUTER_POLICY", "cache_aware"),
           "--request-timeout-secs", setting("ROUTER_TIMEOUT_SECS", 21600),
           "--worker-startup-timeout-secs", env.get("VLLM_TEST_MAX_WAIT") or "600",
           "--health-check-timeout-secs", setting("ROUTER_HEALTH_TIMEOUT_SECS", 30),
           "--prometheus-host", setting("ROUTER_PROMETHEUS_HOST", "127.0.0.1"),
           "--prometheus-port", reserve(setting("ROUTER_PROMETHEUS_PORT", 29000))]
    for name, flag in [("PREFILL_POLICY", "--prefill-policy"), ("DECODE_POLICY", "--decode-policy"),
                       ("INTRA_NODE_DP_SIZE", "--intra-node-data-parallel-size")]:
        if value := setting(name):
            cmd.extend([flag, value])
    cmd.extend(downstream)
    cmd.extend(split_options(setting("ROUTER_EXTRA_ARGS")))
    return PDPlan(replicas, int(router_port), cmd)


def transfer_occurred(root):
    markers = ("Receiving Mooncake KV", "pulling kv_caches", "MooncakeXferMetadata")
    for filepath in root.rglob("*"):
        if not filepath.is_file() or filepath.suffix not in {".log", ".txt"}:
            continue
        with filepath.open(errors="replace") as log:
            for line in log:
                if any(marker in line for marker in markers) or ("Sending to " in line and " done" in line):
                    return True
    return False
