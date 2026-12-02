"""用 Nix Flake 配置 XCPU 开发环境，用 Meson 构建算子库。"""

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import distributions
from pathlib import Path
from urllib.parse import unquote, urlsplit


def run(*args, **env):
    subprocess.run(
        args,
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, **env},
        check=True,
    )


def pip(venv, command, *arguments, cpu_index=False, **env):
    if cpu_index:
        arguments = (
            "--extra-index-url",
            "https://download.pytorch.org/whl/cpu",
            "--index-strategy",
            "unsafe-best-match",
            *arguments,
        )
    run("uv", "pip", command, "--python", venv / "bin/python", *arguments, **env)


def build_dependencies_installed(python, mcpu, build_requirements):
    if not python.is_file():
        return False

    site_paths = json.loads(
        subprocess.check_output(
            [
                python,
                "-I",
                "-c",
                "import json, sysconfig; print(json.dumps(sysconfig.get_paths()))",
            ],
            text=True,
        )
    )
    packages = {
        dist.name.lower().replace("_", "-"): dist
        for dist in distributions(path={site_paths["purelib"], site_paths["platlib"]})
    }
    for name, version in build_requirements.items():
        if name not in packages or (version and packages[name].version != version):
            return False

    installed = packages.get("torch-mcpu")
    source = (
        json.loads(installed.read_text("direct_url.json") or "{}") if installed else {}
    )
    url = urlsplit(source.get("url", ""))
    return url.scheme == "file" and Path(unquote(url.path)).resolve() == mcpu.resolve()


def prepare_environment(venv, mcpu):
    build_requirements = {
        "torch": "2.11.0+cpu",
        "setuptools": "77.0.3",
        "wheel": None,
        "packaging": None,
        "numpy": None,
        "pip": None,
    }
    python = venv / "bin/python"
    if build_dependencies_installed(python, mcpu, build_requirements):
        return

    if not python.exists():
        run("uv", "venv", "--python", sys.executable, venv)
    requirements = [
        f"{name}=={version}" if version else name
        for name, version in build_requirements.items()
    ]
    pip(venv, "install", *requirements, cpu_index=True)
    pip(
        venv,
        "install",
        "--no-build-isolation",
        "--no-deps",
        "--reinstall-package",
        "torch-mcpu",
        mcpu,
        TORCH_MCPU_ENABLE_MEMORY_PROTECTION="ON",
    )


def onednn_source(venv):
    sources = venv / "src"
    sources.mkdir(exist_ok=True)
    source = sources / "onednn-v3.10"
    if not (source / "CMakeLists.txt").is_file():
        # Keep partial downloads and extraction out of the source directory.
        with tempfile.TemporaryDirectory(dir=sources) as staging:
            staging = Path(staging)
            archive = staging / "onednn.tar.gz"
            tree = staging / "source"
            tree.mkdir()
            run(
                "curl",
                "-fL",
                "--retry",
                "2",
                "-o",
                archive,
                "https://codeload.github.com/oneapi-src/oneDNN/tar.gz/refs/tags/v3.10",
            )
            run("tar", "-xf", archive, "--strip-components=1", "-C", tree)
            tree.rename(source)
    return source


def install_stack(venv, vllm, mpi, plugin, jobs):
    pip(
        venv,
        "install",
        "torchaudio==2.11.0+cpu",
        "torchvision==0.26.0+cpu",
        "-r",
        vllm / "requirements/build/cpu.txt",
        "-r",
        vllm / "requirements/cpu.txt",
        cpu_index=True,
    )
    pip(
        venv,
        "install",
        "--no-build-isolation",
        "--no-deps",
        mpi,
        CXX="mpicxx",
        MAX_JOBS=str(jobs),
    )
    pip(venv, "install", "--no-build-isolation", "--no-deps", "-e", plugin)
    pip(venv, "install", "--no-binary", "mpi4py", "mpi4py", MPICC="mpicc")
    pip(
        venv,
        "install",
        "--no-build-isolation",
        "--no-deps",
        "-e",
        vllm,
        VLLM_TARGET_DEVICE="cpu",
        MAX_JOBS=str(jobs),
        FETCHCONTENT_SOURCE_DIR_ONEDNN=str(onednn_source(venv)),
        CMAKE_ARGS="-DCMAKE_MODULE_LINKER_FLAGS=-Wl,-z,noexecstack",
    )
    pip(venv, "uninstall", "triton")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s {setup,shell,clangd} ...",
        add_help=False,
        epilog="首次请在 VS Code 打开的文件夹中运行 setup。详细参数见 子命令 --help。",
    )
    parser.add_argument("-h", "--help", action="help", help="显示帮助并退出。")
    commands = parser.add_subparsers(
        dest="action", title="子命令", metavar="{setup,shell,clangd}", required=True
    )
    setup = commands.add_parser(
        "setup",
        help="首次配置开发环境，并合并当前目录的 VS Code 设置。",
        description=(
            "需要 Linux x86_64、Python 3、Nix 和包含 Meson 构建文件的 torch_xcpu。"
            "克隆缺失的仓库需要 GitHub SSH 访问权限。"
            "补齐仓库，在 .venv 安装依赖，构建 torch_xcpu 和 vLLM CPU，"
            "最后合并命令执行目录的 .vscode/settings.json。修正报错后可重新运行。"
        ),
        add_help=False,
    )
    shell = commands.add_parser(
        "shell",
        help="进入日常开发环境，激活项目的 .venv。",
        description="通过 nix develop 在当前目录进入开发环境。使用 exit 退出。",
        add_help=False,
    )
    clangd = commands.add_parser(
        "clangd",
        help="用 Meson 编译数据库启动 C/C++ 语言服务器。",
        description="使用 setup 生成的 compile_commands.json。可以在 -- 后传入 clangd 参数。",
        add_help=False,
    )
    for command in (setup, shell, clangd):
        command.add_argument("-h", "--help", action="help", help="显示帮助并退出。")
    for command in (setup, clangd):
        command.add_argument(
            "--preset",
            choices=("release", "release_debug", "benchmark", "debug", "record_detail"),
            default="debug",
            help="Meson 构建预设，默认 debug。",
        )
    setup.add_argument("--jobs", type=int, default=6, help="并行编译任务数，默认 6。")

    args, extra = parser.parse_known_args(sys.argv[1:] or ["--help"])
    if extra and args.action != "clangd":
        parser.error(f"无法识别参数 {shlex.join(extra)}")
    if args.action == "setup" and args.jobs < 1:
        setup.error("--jobs 必须是正整数")
    if extra[:1] == ["--"]:
        extra = extra[1:]
    return args, extra


def nix_develop(root, *command):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise SystemExit("此开发环境需要 Linux x86_64。")
    nix = shutil.which("nix")
    if not nix:
        raise SystemExit(
            "找不到 nix。请先按 https://nixos.org/download/ 安装 Nix，"
            "重新打开终端后运行原命令。"
        )
    os.execv(
        nix,
        [
            nix,
            "--extra-experimental-features",
            "nix-command flakes",
            "develop",
            str(root),
            "--command",
            *command,
        ],
    )


def enter_dev_environment(root, *, preserve_stdout=False):
    if not os.environ.get("XCPU_DEV_FLAKE"):
        command = ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
        if preserve_stdout:
            # Nix setup hooks can log to stdout before the language server starts.
            stdout = os.dup(1)
            os.set_inheritable(stdout, True)
            os.dup2(2, 1)
            command = [
                "bash",
                "-c",
                f'exec "$@" >&{stdout} {stdout}>&-',
                "bash",
                *command,
            ]
        nix_develop(root, *command)


def open_development_shell(root, venv):
    activation = venv / "bin/activate"
    if not activation.is_file() or not (venv / "bin/python").is_file():
        script = shlex.quote(str(Path(__file__).resolve()))
        raise SystemExit(f"请先在工作区目录执行 python3 {script} setup。")
    nix_develop(root, "bash", "--rcfile", str(activation), "-i")


def launch_clangd(root, preset, arguments):
    build_dir = meson_build_dir(root / "torch_xcpu", preset)
    if not (build_dir / "compile_commands.json").is_file():
        script = shlex.quote(str(Path(__file__).resolve()))
        raise SystemExit(
            f"找不到 {build_dir / 'compile_commands.json'}。\n"
            f"请先在工作区目录执行 python3 {script} setup --preset {preset}。"
        )
    enter_dev_environment(root, preserve_stdout=True)
    # GCC's OpenMP header is in a builtin directory that clangd omits.
    env = os.environ.copy()
    if openmp_include := env.get("XCPU_CLANGD_OPENMP_INCLUDE"):
        env["CPATH"] = os.pathsep.join(filter(None, (openmp_include, env.get("CPATH"))))
    os.execvpe(
        "clangd",
        [
            "clangd",
            "--enable-config=0",
            f"--compile-commands-dir={build_dir}",
            f"--query-driver={shutil.which('g++')}",
            *arguments,
        ],
        env,
    )


def meson_build_dir(xcpu, preset):
    suffix = "" if preset == "debug" else f"-{preset}"
    return xcpu / "build" / f"meson-nix{suffix}"


def checkout_repositories(root):
    repositories = {}
    for owner, name, branch in (
        ("ict-infra", "torch_mcpu", "dev/0.31"),
        ("ict-infra", "torch_xcpu", "dev/0.31"),
        ("ict-infra", "vllm", "dev/0.31"),
        ("ict-infra", "torch_mpi_ext", "mpi_dev"),
        ("kzwrime", "vllm-xcpu-plugin", "dev/0.31"),
    ):
        source = root / name
        if not (source / ".git").exists():
            url = f"git@github.com:{owner}/{name}.git"
            try:
                run("git", "clone", "--branch", branch, url, source)
            except subprocess.CalledProcessError as error:
                raise SystemExit(
                    f"无法克隆 {url} 的 {branch} 分支。请根据上方 Git 报错检查网络和"
                    "目标目录。如果是权限错误，请配置有仓库访问权限的 GitHub SSH 密钥，"
                    "再用 ssh -T git@github.com 检查连接。"
                ) from error
        repositories[name] = source
    return repositories


def build_xcpu(xcpu, venv, preset, jobs):
    python = venv / "bin/python"
    run(
        python,
        xcpu / "scripts/build.py",
        "all",
        "--build-dir",
        meson_build_dir(xcpu, preset),
        "--jobs",
        str(jobs),
        "--prefix",
        venv,
        PATH=f"{venv / 'bin'}{os.pathsep}{os.environ['PATH']}",
        VIRTUAL_ENV=str(venv),
        PRESET=preset,
    )
    run(python, "-I", "-c", "import torch_xcpu; print(torch_xcpu.get_library_path())")


def setup_workspace(root, venv, args):
    if not os.environ.get("XCPU_DEV_FLAKE"):
        print("正在准备 Nix 工具链。首次运行会下载依赖。", flush=True)
    enter_dev_environment(root)

    print("准备组件仓库", flush=True)
    repositories = checkout_repositories(root)
    xcpu = repositories["torch_xcpu"]

    print("准备 Python 虚拟环境，安装 PyTorch CPU 和 torch_mcpu", flush=True)
    prepare_environment(venv, repositories["torch_mcpu"])

    print("用 Meson 构建并验证 torch_xcpu", flush=True)
    build_xcpu(xcpu, venv, args.preset, args.jobs)

    print("构建并验证 vLLM CPU、MPI 扩展和插件，这一步可能需要较长时间", flush=True)
    install_stack(
        venv,
        repositories["vllm"],
        repositories["torch_mpi_ext"],
        repositories["vllm-xcpu-plugin"],
        args.jobs,
    )
    run(
        venv / "bin/python",
        "-I",
        "-c",
        "from vllm.platforms import current_platform; "
        "assert type(current_platform).__name__ == 'McpuPlatform'; print(type(current_platform).__name__)",
        OMP_NUM_THREADS="2",
    )

    print("合并当前工作区的 VS Code 设置", flush=True)
    subprocess.run([sys.executable, root / "scripts/vscode-settings.py"], check=True)

    script = shlex.quote(str(Path(__file__).resolve()))
    build_dir = meson_build_dir(xcpu, args.preset)
    quoted_build = shlex.quote(str(build_dir))
    print(f"""
环境配置完成。
进入日常开发环境  python3 {script} shell
修改 torch_xcpu 后，在开发环境中增量构建和安装  meson install -C {quoted_build}
启动 clangd  python3 {script} clangd --preset {args.preset}
编译数据库  {build_dir / "compile_commands.json"}
""")


def main():
    args, clangd_args = parse_args()
    root = Path(__file__).resolve().parents[1]
    venv = root / ".venv"
    if args.action == "setup":
        setup_workspace(root, venv, args)
    elif args.action == "shell":
        open_development_shell(root, venv)
    else:
        launch_clangd(root, args.preset, clangd_args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(
            "配置步骤失败，请根据上方报错修正后重新运行 setup。",
            file=sys.stderr,
        )
        sys.exit(error.returncode)
