"""The coded network (p2p/net.c): an NCCL network plugin that sends every message between nodes coded losslessly, built
on first use. env() is what makes a process's NCCL use it (bench/pp/netns.sh sets it under P2P_NET_CODE).

    python -m p2p.net       # build it and print the library's path
"""
import hashlib
import os
import subprocess

NAME = "Coded"


def plugin() -> str:
    """The plugin's library, built from net.c (cached by its source) with the system's libzstd."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "net.c")
    tag = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
    lib = os.path.join(os.path.expanduser("~/.cache/p2p"), f"net-{tag}", "libnccl-net-coded.so")
    if not os.path.exists(lib):
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        part = f"{lib}.{os.getpid()}"
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", part, src, "-l:libzstd.so.1", "-lpthread"], check=True)
        os.replace(part, lib)
    return lib


def env() -> dict:
    """NCCL over the plugin, and every point-to-point message as one buffer (NCCL's LL protocol, which it uses up to
    16 KB, would double a small message's bytes with its flags)."""
    return {"NCCL_NET": NAME, "NCCL_NET_PLUGIN": plugin(), "NCCL_P2P_LL_THRESHOLD": "0"}


if __name__ == "__main__":
    print(plugin())
