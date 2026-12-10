#!/bin/bash
# netns.sh D cmd...: run cmd in a throwaway network namespace whose loopback delays every packet by D ms, one way, with
# NCCL and gloo forced onto sockets over it, so processes on one machine talk as nodes on a network would. As nodes should:
# P2P_NET_IDLE_RESTART=0: TCP keeps its send window over idle links (net.ipv4.tcp_slow_start_after_idle).
# P2P_NET_BUF=67108864: TCP's buffers may grow that large (net.ipv4.tcp_rmem, tcp_wmem), so a node that reads a link late,
# behind other requests' passes, doesn't stop its sender (the data would then wait a round trip).
D=$1; shift
export P2P_NET_DELAY_MS=$D        # for the runs' records
export NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
# P2P_NET_CODE=1: NCCL over p2p/net.c, every message coded losslessly, the uplink paced there at P2P_PP_MBPS.
[ -z "$P2P_NET_CODE" ] || eval "$(python -P -c 'from p2p import net; print(*(f"export {k}={v}" for k, v in net.env().items()))')"
exec unshare -rn sh -c 'ip link set lo up && sysctl -qw net.ipv4.tcp_slow_start_after_idle=${P2P_NET_IDLE_RESTART:-1} &&
    { [ -z "$P2P_NET_BUF" ] || sysctl -qw net.ipv4.tcp_rmem="4096 131072 $P2P_NET_BUF" net.ipv4.tcp_wmem="4096 16384 $P2P_NET_BUF"; } &&
    { [ "$0" = 0 ] || tc qdisc add dev lo root netem delay "$0"ms limit 100000; } && exec "$@"' "$D" "$@"
