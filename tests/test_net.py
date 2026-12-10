"""The coded network (p2p/net.c) under NCCL: two processes on two GPUs over sockets, as between machines. Every message
arrives exactly as sent (bf16 like hidden states, integers, odd sizes, megabytes, both ways at once), and the hidden
states take fewer bytes on the wire. Needs two GPUs."""
import ctypes
import json
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from p2p import net


def _messages(seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    hidden = lambda rows: (torch.randn(rows, 5120, generator=g) * torch.rand(5120, generator=g) * 4).bfloat16()
    return [hidden(1), hidden(4), hidden(64), torch.randint(0, 248320, (65,), generator=g),
            torch.randint(0, 255, (3,), generator=g, dtype=torch.uint8), hidden(200),
            torch.zeros(1000, dtype=torch.bfloat16)]


def _run(rank: int, port: int, out: str) -> None:
    os.environ |= net.env() | {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "NCCL_P2P_DISABLE": "1",
                               "NCCL_SHM_DISABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo"}
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device(f"cuda:{rank}"))
    other, same = 1 - rank, []
    for _ in range(3):                          # both ways at once (one group, or each rank's receives hold its sends)
        mine, theirs = _messages(rank), _messages(other)
        got = [torch.empty_like(t, device="cuda") for t in theirs]
        ops = [dist.P2POp(dist.irecv, t, other) for t in got] + [dist.P2POp(dist.isend, t.cuda(), other) for t in mine]
        for w in dist.batch_isend_irecv(ops):
            w.wait()
        same.append(all(torch.equal(a.cpu(), b) for a, b in zip(got, theirs)))
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()
    json.dump(same, open(f"{out}/{rank}.json", "w"))


def test_messages_arrive_exactly_and_hidden_states_take_fewer_bytes(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_run, args=(port, str(tmp_path)), nprocs=2)
    assert all(all(json.load(open(f"{tmp_path}/{r}.json"))) for r in range(2))
    lib = ctypes.CDLL(net.plugin())             # the coding the wire carries (p2p_net_code), on the hidden states
    lib.p2p_net_bound.restype, lib.p2p_net_bound.argtypes = ctypes.c_size_t, [ctypes.c_size_t]
    lib.p2p_net_code.restype = ctypes.c_size_t
    lib.p2p_net_code.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    raw = wire = 0
    for t in (t for t in _messages(0) if t.dtype == torch.bfloat16 and t.any()):
        n = t.numel() * t.element_size()
        out = torch.empty(lib.p2p_net_bound(n), dtype=torch.uint8)
        raw, wire = raw + n, wire + lib.p2p_net_code(t.data_ptr(), n, out.data_ptr())
    print(f"\nraw {raw} bytes, coded {wire} ({raw / wire:.2f}x)")
    assert raw and wire < raw / 1.2
