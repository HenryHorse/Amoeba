#!/usr/bin/env python3
"""
Preprocess ISCX 2016 VPN/NonVPN PCAP files into Amoeba-compatible numpy format.

This script parses PCAP files from the ISCX VPN-NonVPN 2016 dataset and
converts them into the per-flow sequence format that Amoeba's discriminators
and RL agent expect.

Labelling convention (mirrors Amoeba's Tor usage):
    VPN traffic    → label = 0  (censored traffic the agent must transform)
    NonVPN traffic → label = 1  (benign baseline the agent tries to mimic)

    This is the same convention as the original Amoeba Tor dataset where
    Tor=0 and benign=1.  The discriminator is trained with BCE loss so its
    output is P(label=1) = P(benign).  The RL agent is rewarded when
    discriminator output > 0.5 (i.e. the modified VPN flow is classified as
    benign), which is the correct evasion direction.

Each flow is stored as a numpy array of shape (seq_len, 2):
    Column 0 : signed packet size in bytes
                + = forward  (same direction as the first packet in the flow)
                - = backward (reverse direction)
    Column 1 : inter-arrival time in seconds since the previous packet

Output .npy files (all written to <amoeba_root>/data/preprocessed/):
    iscx_clf_train_X.npy  / iscx_clf_train_y.npy  – discriminator training set
    iscx_agent_train_X.npy                         – RL agent training set (VPN only, label=0)
    iscx_val_X.npy        / iscx_val_y.npy         – validation set
    iscx_test_X.npy       / iscx_test_y.npy        – test set
    iscx_stat_scaler.npy                            – shape (2, 166): [mean, std]

Usage
-----
    python data/preprocess_iscx.py [--root ROOT] [--output-dir DIR] [--max-unit N]

    --root       Root directory that contains NonVPN-PCAPs-01/, VPN-PCAPS-01/,
                 VPN-PCAPs-02/ (default: two levels above this script)
    --output-dir Where to write .npy files (default: data/preprocessed/)
    --max-unit   MAX_UNIT byte value for normalization (default: 1448)
"""

import os
import sys
import struct
import json
import glob
import random
import argparse
import numpy as np

# ── Allow importing generate_statistics from Amoeba src ───────────────────────
_SRC_DIR = os.path.join(os.path.dirname(__file__), '..', 'src')
sys.path.insert(0, os.path.abspath(_SRC_DIR))
from utils import generate_statistics  # noqa: E402

# ── Dataset layout ─────────────────────────────────────────────────────────────
VPN_DIRS    = ["VPN-PCAPS-01", "VPN-PCAPs-02"]
NONVPN_DIRS = ["NonVPN-PCAPs-01", "NonVPN-PCAPs-02", "NonVPN-PCAPs-03"]

# ── Preprocessing hyper-parameters ────────────────────────────────────────────
MIN_FLOW_LEN = 5      # discard flows with fewer packets than this
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15   # test = 1 - TRAIN - VAL = 0.15
RANDOM_SEED  = 42

# ── PCAP link-type constants ───────────────────────────────────────────────────
_LINKTYPE_ETHERNET = 1    # 14-byte Ethernet II header before IP
_LINKTYPE_RAW_IP   = 101  # IP packet starts at byte 0 (no link header)


# ══════════════════════════════════════════════════════════════════════════════
# Shared IP / TCP / UDP parsing helpers
# ══════════════════════════════════════════════════════════════════════════════

def _ethernet_ip_off(raw_data):
    """Return the byte offset where IPv4 starts in an Ethernet frame, or None."""
    if len(raw_data) < 14:
        return None
    ethertype = struct.unpack('>H', raw_data[12:14])[0]
    ip_off = 14
    if ethertype == 0x8100:          # 802.1Q VLAN tag
        if len(raw_data) < 18:
            return None
        ethertype = struct.unpack('>H', raw_data[16:18])[0]
        ip_off = 18
    return ip_off if ethertype == 0x0800 else None


def _linktype_ip_off(raw_data, linktype):
    """Return the byte offset where IPv4 starts, given the link layer type.

    Returns None if the packet is not an IPv4 frame or if the link type is
    not supported.
    """
    if linktype == _LINKTYPE_ETHERNET:
        return _ethernet_ip_off(raw_data)
    if linktype == _LINKTYPE_RAW_IP:
        # Confirm the version nibble is 4 (IPv4)
        return 0 if (len(raw_data) >= 1 and (raw_data[0] >> 4) == 4) else None
    return None


def _parse_ipv4_tcp_udp(raw_data, ip_off):
    """Parse an IPv4/TCP/UDP payload from *raw_data* starting at *ip_off*.

    Returns a dict with keys:
        src_ip, dst_ip, src_port, dst_port, proto, size
    where *size* is the TCP or UDP application payload in bytes (zero-payload
    packets such as pure ACKs are skipped and return None).

    Returns None for any non-IPv4, non-TCP/UDP, or zero-payload packet.
    """
    ip = raw_data[ip_off:]
    if len(ip) < 20:
        return None
    ihl     = (ip[0] & 0x0F) * 4
    tot_len = struct.unpack('>H', ip[2:4])[0]
    proto   = ip[9]
    src_ip  = struct.unpack('>I', ip[12:16])[0]
    dst_ip  = struct.unpack('>I', ip[16:20])[0]

    t_off = ihl
    if proto == 6:                # TCP
        if len(ip) < t_off + 13:
            return None
        src_port, dst_port = struct.unpack('>HH', ip[t_off:t_off + 4])
        tcp_hdr_len = ((ip[t_off + 12] >> 4) & 0xF) * 4
        payload_len = tot_len - ihl - tcp_hdr_len
    elif proto == 17:             # UDP
        if len(ip) < t_off + 4:
            return None
        src_port, dst_port = struct.unpack('>HH', ip[t_off:t_off + 4])
        payload_len = tot_len - ihl - 8   # UDP header is always 8 bytes
    else:
        return None               # ICMP, GRE, etc. — not relevant

    # Mirror Amoeba's original crawler: skip packets with no payload
    # (pure ACKs, SYNs, FINs) — they carry no application-layer signal.
    if payload_len <= 0:
        return None

    return dict(
        src_ip=src_ip, dst_ip=dst_ip,
        src_port=src_port, dst_port=dst_port,
        proto=proto,
        size=payload_len,   # TCP/UDP payload bytes only, matching tcp.len
    )


# ══════════════════════════════════════════════════════════════════════════════
# Pure-Python PCAP and PCAPng parsers  (no scapy / dpkt dependency)
# ══════════════════════════════════════════════════════════════════════════════

def _iter_pcap_packets(filepath):
    """Iterate over IPv4/TCP/UDP packets in a standard libpcap (.pcap) file.

    Handles:
      - little-endian and big-endian byte orders
      - microsecond and nanosecond timestamp resolutions
      - Ethernet (linktype=1) and Raw-IP (linktype=101) link layers
      - pcapng files: transparently delegates to _iter_pcapng_packets()

    Yields dicts: {ts, src_ip, dst_ip, src_port, dst_port, proto, size}
    where *size* is TCP/UDP payload length in bytes (zero-payload packets
    are skipped).
    """
    with open(filepath, 'rb') as fh:
        raw_hdr = fh.read(24)
        if len(raw_hdr) < 24:
            return

        # Determine byte order by reading the 4-byte magic as little-endian.
        #
        # A LE PCAP file stores the bytes [d4 c3 b2 a1] on disk.
        # struct.unpack('<I', b'\xd4\xc3\xb2\xa1') = 0xa1b2c3d4   ← LE magic
        #
        # A BE PCAP file stores the bytes [a1 b2 c3 d4] on disk.
        # struct.unpack('<I', b'\xa1\xb2\xc3\xd4') = 0xd4c3b2a1   ← BE magic
        magic_le = struct.unpack('<I', raw_hdr[:4])[0]

        if   magic_le == 0xa1b2c3d4:  endian, ns_ts = '<', False  # LE μs
        elif magic_le == 0xa1b23c4d:  endian, ns_ts = '<', True   # LE ns
        elif magic_le == 0xd4c3b2a1:  endian, ns_ts = '>', False  # BE μs
        elif magic_le == 0x4d3cb2a1:  endian, ns_ts = '>', True   # BE ns
        elif magic_le == 0x0a0d0d0a:                               # pcapng
            yield from _iter_pcapng_packets(filepath)
            return
        else:
            return  # unrecognised file format

        # Global header layout (bytes 4-23, 20 bytes):
        #   major(H2) minor(H2) thiszone(i4) sigfigs(I4) snaplen(I4) linktype(I4)
        _, _, _, _, _, linktype = struct.unpack(endian + 'HHiIII', raw_hdr[4:])

        if linktype not in (_LINKTYPE_ETHERNET, _LINKTYPE_RAW_IP):
            return  # unsupported link layer (e.g. Linux SLL, 802.11, …)

        while True:
            rec_hdr = fh.read(16)
            if len(rec_hdr) < 16:
                break
            ts_sec, ts_sub, incl_len, _ = struct.unpack(endian + 'IIII', rec_hdr)
            raw = fh.read(incl_len)
            if len(raw) < incl_len:
                break

            ts = ts_sec + (ts_sub * 1e-9 if ns_ts else ts_sub * 1e-6)

            ip_off = _linktype_ip_off(raw, linktype)
            if ip_off is None:
                continue

            pkt = _parse_ipv4_tcp_udp(raw, ip_off)
            if pkt is None:
                continue

            pkt['ts'] = ts
            yield pkt


def _iter_pcapng_packets(filepath):
    """Iterate over IPv4/TCP/UDP packets in a pcapng (.pcapng) file.

    Handles:
      - Section Header Blocks  (SHB, type 0x0A0D0D0A)
      - Interface Description Blocks (IDB, type 0x00000001)
      - Enhanced Packet Blocks (EPB, type 0x00000006)
      - Obsolete Packet Blocks (OPB, type 0x00000002)

    Timestamps default to 1-microsecond resolution (pcapng default).
    Yields the same dict format as _iter_pcap_packets.
    """
    _SHB = 0x0A0D0D0A
    _IDB = 0x00000001
    _OPB = 0x00000002
    _EPB = 0x00000006

    with open(filepath, 'rb') as fh:
        # ── Section Header Block (must be first block) ─────────────────────────
        shb_type_raw = fh.read(4)
        if len(shb_type_raw) < 4:
            return
        if struct.unpack('<I', shb_type_raw)[0] != _SHB:
            return  # not a pcapng file

        shb_len_raw = fh.read(4)
        if len(shb_len_raw) < 4:
            return
        bom_raw = fh.read(4)
        if len(bom_raw) < 4:
            return

        # The Byte-Order Magic tells us the file endianness.
        # Reading with '<I': 0x1A2B3C4D means LE, 0x4D3C2B1A means BE.
        bom = struct.unpack('<I', bom_raw)[0]
        if   bom == 0x1A2B3C4D:  endian = '<'
        elif bom == 0x4D3C2B1A:  endian = '>'
        else: return  # corrupt BOM

        shb_len = struct.unpack(endian + 'I', shb_len_raw)[0]
        # Skip remainder of SHB (type(4) + len(4) + bom(4) already consumed).
        fh.seek(shb_len - 12, 1)

        # Interface list: index → linktype (populated by IDB blocks).
        interfaces = []

        while True:
            # ── Read generic block type + total length ─────────────────────────
            type_raw = fh.read(4)
            if not type_raw or len(type_raw) < 4:
                break
            btype = struct.unpack(endian + 'I', type_raw)[0]

            len_raw = fh.read(4)
            if len(len_raw) < 4:
                break
            blen = struct.unpack(endian + 'I', len_raw)[0]

            # Body = block contents minus the 8-byte header and 4-byte trailer.
            body_len = max(blen - 12, 0)
            body = fh.read(body_len) if body_len > 0 else b''
            fh.read(4)  # trailing block length (discard)

            # ── Interface Description Block ────────────────────────────────────
            if btype == _IDB:
                if len(body) >= 2:
                    linktype = struct.unpack(endian + 'H', body[:2])[0]
                    interfaces.append(linktype)

            # ── Enhanced Packet Block ──────────────────────────────────────────
            elif btype == _EPB:
                if len(body) < 20:
                    continue
                iface_id = struct.unpack(endian + 'I', body[0:4])[0]
                ts_high  = struct.unpack(endian + 'I', body[4:8])[0]
                ts_low   = struct.unpack(endian + 'I', body[8:12])[0]
                caplen   = struct.unpack(endian + 'I', body[12:16])[0]
                ts = ((ts_high << 32) | ts_low) / 1_000_000.0  # μs resolution

                linktype = (interfaces[iface_id]
                            if iface_id < len(interfaces)
                            else _LINKTYPE_ETHERNET)
                pkt_data = body[20:20 + caplen]

                ip_off = _linktype_ip_off(pkt_data, linktype)
                if ip_off is None:
                    continue
                pkt = _parse_ipv4_tcp_udp(pkt_data, ip_off)
                if pkt is None:
                    continue
                pkt['ts'] = ts
                yield pkt

            # ── Obsolete Packet Block ──────────────────────────────────────────
            elif btype == _OPB:
                # Layout: iface_id(H2) drops(H2) ts_high(I4) ts_low(I4)
                #         caplen(I4) origlen(I4) packet_data(variable)
                if len(body) < 16:
                    continue
                iface_id = struct.unpack(endian + 'H', body[0:2])[0]
                ts_high  = struct.unpack(endian + 'I', body[4:8])[0]
                ts_low   = struct.unpack(endian + 'I', body[8:12])[0]
                caplen   = struct.unpack(endian + 'I', body[12:16])[0]
                ts = ((ts_high << 32) | ts_low) / 1_000_000.0

                linktype = (interfaces[iface_id]
                            if iface_id < len(interfaces)
                            else _LINKTYPE_ETHERNET)
                pkt_data = body[16:16 + caplen]

                ip_off = _linktype_ip_off(pkt_data, linktype)
                if ip_off is None:
                    continue
                pkt = _parse_ipv4_tcp_udp(pkt_data, ip_off)
                if pkt is None:
                    continue
                pkt['ts'] = ts
                yield pkt

            elif btype == _SHB:
                # Nested section header — re-detect endianness and reset ifaces.
                if len(body) >= 4:
                    bom2 = struct.unpack('<I', body[0:4])[0]
                    if   bom2 == 0x1A2B3C4D:  endian = '<'
                    elif bom2 == 0x4D3C2B1A:  endian = '>'
                interfaces = []

            # else: SPB or unknown block — body already consumed, just continue.


# ══════════════════════════════════════════════════════════════════════════════
# Flow extraction
# ══════════════════════════════════════════════════════════════════════════════

def _build_flows(packets, min_pkts=MIN_FLOW_LEN):
    """
    Group packets into bidirectional TCP/UDP flows keyed by their 5-tuple.

    The direction of the first observed packet in each flow is *forward*
    (positive size); packets arriving on the reverse 5-tuple are *backward*
    (negative size).

    Note on flow grouping vs. the original Amoeba crawler
    ------------------------------------------------------
    Amoeba's Tor/V2ray crawlers used tshark's ``tcp.stream`` field, which
    tracks TCP sequence numbers and correctly splits connections that reuse
    the same 5-tuple.  Here we use the 5-tuple, which is simpler but can
    merge consecutive TCP sessions on the same port pair into one "flow".
    For the ISCX PCAP files this is largely harmless because each PCAP
    captures a single, short-lived application session.

    Parameters
    ----------
    packets  : iterable of dicts as returned by _iter_pcap_packets
    min_pkts : discard flows shorter than this threshold

    Returns
    -------
    list of ndarray, shape (seq_len, 2): [[signed_size, IAT_seconds], …]
    """
    # fwd_key → list of (timestamp, signed_size)
    fwd_table  = {}
    # rev_key  → fwd_key  (for reverse lookup without duplicating data)
    rev_lookup = {}

    for pkt in packets:
        fwd_key = (pkt['src_ip'], pkt['dst_ip'],
                   pkt['src_port'], pkt['dst_port'], pkt['proto'])
        rev_key = (pkt['dst_ip'], pkt['src_ip'],
                   pkt['dst_port'], pkt['src_port'], pkt['proto'])

        if fwd_key in fwd_table:
            fwd_table[fwd_key].append((pkt['ts'],  pkt['size']))
        elif rev_key in rev_lookup:
            k = rev_lookup[rev_key]
            fwd_table[k].append((pkt['ts'], -pkt['size']))
        else:
            fwd_table[fwd_key] = [(pkt['ts'], pkt['size'])]
            rev_lookup[rev_key] = fwd_key

    flows = []
    for pkts in fwd_table.values():
        if len(pkts) < min_pkts:
            continue
        # Sort by timestamp (packets from different files can be interleaved)
        pkts_sorted = sorted(pkts, key=lambda x: x[0])
        seq = []
        prev_ts = pkts_sorted[0][0]
        for ts, signed_size in pkts_sorted:
            iat = ts - prev_ts
            seq.append([float(signed_size), float(iat)])
            prev_ts = ts
        flows.append(np.array(seq, dtype=np.float64))

    return flows


def _pcap_dir_to_flows(directory, label, verbose=True):
    """
    Parse all PCAP/PCAPng files in *directory*, extract flows, assign *label*.

    Returns
    -------
    flows  : list of ndarray (seq_len, 2)
    labels : list of float (all equal to label)
    """
    pcap_paths = sorted(
        glob.glob(os.path.join(directory, '*.pcap')) +
        glob.glob(os.path.join(directory, '*.pcapng'))
    )
    if not pcap_paths:
        print(f"  WARNING: no PCAP files found in {directory}")
        return [], []

    all_flows = []
    for path in pcap_paths:
        fname = os.path.basename(path)
        if verbose:
            print(f"  {fname} ... ", end='', flush=True)
        packets = list(_iter_pcap_packets(path))
        flows   = _build_flows(packets)
        all_flows.extend(flows)
        if verbose:
            print(f"{len(flows)} flows  (from {len(packets)} packets)")

    labels = [float(label)] * len(all_flows)
    return all_flows, labels


# ══════════════════════════════════════════════════════════════════════════════
# Stat-scaler computation
# ══════════════════════════════════════════════════════════════════════════════

def _compute_stat_scaler(flows):
    """
    Compute mean and std of the 166-dim statistical feature vectors over
    *flows* (the training set).  Returns array of shape (2, 166).
    """
    print("  Computing 166-dim statistics for each flow ...", flush=True)
    stats = np.array([generate_statistics(f) for f in flows], dtype=np.float64)
    mean  = stats.mean(axis=0)
    std   = stats.std(axis=0)
    return np.stack([mean, std], axis=0)   # shape (2, 166)


# ══════════════════════════════════════════════════════════════════════════════
# Train / val / test split  (stratified by label)
# ══════════════════════════════════════════════════════════════════════════════

def _stratified_split(flows, labels, seed=RANDOM_SEED):
    """
    Stratified train / val / test split preserving VPN / NonVPN ratio.

    Returns
    -------
    X_train, y_train, X_agent, X_val, y_val, X_test, y_test
        where X_agent is the VPN-only subset of the training split
        (label=0, used to train the RL agent to produce undetectable traffic).
    """
    rng = random.Random(seed)

    vpn_idx  = [i for i, l in enumerate(labels) if l == 0.0]   # VPN = label 0
    non_idx  = [i for i, l in enumerate(labels) if l == 1.0]   # NonVPN = label 1
    rng.shuffle(vpn_idx)
    rng.shuffle(non_idx)

    def _split(idx):
        n       = len(idx)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * VAL_RATIO)
        return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

    v_tr, v_va, v_te = _split(vpn_idx)
    n_tr, n_va, n_te = _split(non_idx)

    def _gather(idx_list):
        X = np.empty(len(idx_list), dtype=object)
        for pos, i in enumerate(idx_list):
            X[pos] = flows[i]
        y = np.array([labels[i] for i in idx_list], dtype=np.float64)
        return X, y

    train_idx = v_tr + n_tr
    val_idx   = v_va + n_va
    test_idx  = v_te + n_te
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    X_train, y_train = _gather(train_idx)
    X_val,   y_val   = _gather(val_idx)
    X_test,  y_test  = _gather(test_idx)

    # Agent training set = VPN flows (label=0) from the training split.
    # The RL agent takes these and learns to transform them to look NonVPN.
    agent_mask = y_train == 0.0
    X_agent    = X_train[agent_mask]

    return X_train, y_train, X_agent, X_val, y_val, X_test, y_test


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--root',
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')),
        help='Root directory containing NonVPN-PCAPs-01/, VPN-PCAPS-01/, VPN-PCAPs-02/'
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Directory to write .npy files (default: <amoeba_root>/data/preprocessed/)'
    )
    parser.add_argument(
        '--max-unit',
        type=int, default=1448,
        help='MAX_UNIT normalization constant in bytes (default: 1448)'
    )
    args = parser.parse_args()

    root = os.path.abspath(args.root)

    amoeba_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if args.output_dir is None:
        out_dir = os.path.join(amoeba_root, 'data', 'preprocessed')
    else:
        out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    # ── Collect flows ──────────────────────────────────────────────────────────
    all_flows, all_labels = [], []

    # VPN = label 0 (censored traffic the agent must learn to disguise)
    print(f"\n{'='*60}")
    print("VPN traffic  (label = 0, censored)")
    print('='*60)
    for rel_dir in VPN_DIRS:
        full = os.path.join(root, rel_dir)
        if not os.path.isdir(full):
            print(f"  WARNING: {full} not found – skipping")
            continue
        print(f"\n[{rel_dir}]")
        f, l = _pcap_dir_to_flows(full, label=0)
        all_flows.extend(f)
        all_labels.extend(l)
        print(f"  → subtotal: {len(f)} flows")

    # NonVPN = label 1 (benign traffic the agent tries to mimic)
    print(f"\n{'='*60}")
    print("NonVPN traffic  (label = 1, benign)")
    print('='*60)
    for rel_dir in NONVPN_DIRS:
        full = os.path.join(root, rel_dir)
        if not os.path.isdir(full):
            print(f"  WARNING: {full} not found – skipping")
            continue
        print(f"\n[{rel_dir}]")
        f, l = _pcap_dir_to_flows(full, label=1)
        all_flows.extend(f)
        all_labels.extend(l)
        print(f"  → subtotal: {len(f)} flows")

    n_vpn    = sum(1 for l in all_labels if l == 0.0)
    n_nonvpn = sum(1 for l in all_labels if l == 1.0)
    print(f"\nTotal flows: {len(all_flows)}  (VPN={n_vpn}, NonVPN={n_nonvpn})")

    if len(all_flows) == 0:
        print("\nERROR: no flows extracted – check that PCAP directories exist "
              "under --root and contain .pcap files.")
        sys.exit(1)

    # ── Split ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Splitting into train / val / test …")
    print('='*60)
    X_train, y_train, X_agent, X_val, y_val, X_test, y_test = \
        _stratified_split(all_flows, all_labels)

    print(f"  train : {len(X_train):>6}  (VPN={int((y_train==0).sum())}, "
          f"NonVPN={int((y_train==1).sum())})")
    print(f"  val   : {len(X_val):>6}  (VPN={int((y_val==0).sum())}, "
          f"NonVPN={int((y_val==1).sum())})")
    print(f"  test  : {len(X_test):>6}  (VPN={int((y_test==0).sum())}, "
          f"NonVPN={int((y_test==1).sum())})")
    print(f"  agent : {len(X_agent):>6}  (VPN only, label=0, for RL training)")

    # ── Stat scaler ────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Computing stat scaler from training flows …")
    print('='*60)
    scaler = _compute_stat_scaler(list(X_train))   # (2, 166)

    # ── Save ───────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Saving .npy files to: {out_dir}")
    print('='*60)
    prefix = os.path.join(out_dir, 'iscx')

    np.save(f'{prefix}_clf_train_X.npy',   X_train)
    np.save(f'{prefix}_clf_train_y.npy',   y_train)
    np.save(f'{prefix}_agent_train_X.npy', X_agent)
    np.save(f'{prefix}_val_X.npy',         X_val)
    np.save(f'{prefix}_val_y.npy',         y_val)
    np.save(f'{prefix}_test_X.npy',        X_test)
    np.save(f'{prefix}_test_y.npy',        y_test)
    np.save(f'{prefix}_stat_scaler.npy',   scaler)

    saved = [os.path.basename(p) for p in [
        f'{prefix}_clf_train_X.npy', f'{prefix}_clf_train_y.npy',
        f'{prefix}_agent_train_X.npy',
        f'{prefix}_val_X.npy', f'{prefix}_val_y.npy',
        f'{prefix}_test_X.npy', f'{prefix}_test_y.npy',
        f'{prefix}_stat_scaler.npy',
    ]]
    for name in saved:
        print(f"  saved  {name}")

    # ── Write Amoeba config JSON ───────────────────────────────────────────────
    config = {
        "stats_scaler":        "data/preprocessed/iscx_stat_scaler.npy",
        "train_dataset":       {
            "X": "data/preprocessed/iscx_clf_train_X.npy",
            "y": "data/preprocessed/iscx_clf_train_y.npy",
        },
        "agent_train_dataset": {
            "X": "data/preprocessed/iscx_agent_train_X.npy",
        },
        "val_dataset":         {
            "X": "data/preprocessed/iscx_val_X.npy",
            "y": "data/preprocessed/iscx_val_y.npy",
        },
        "test_dataset":        {
            "X": "data/preprocessed/iscx_test_X.npy",
            "y": "data/preprocessed/iscx_test_y.npy",
        },
        "MAX_UNIT":  args.max_unit,
        "MAX_DELAY": 1.0,
        "note": (
            "VPN=0 (censored, to be disguised), NonVPN=1 (benign, to be mimicked). "
            "Matches Amoeba's Tor convention (Tor=0, benign=1). "
            "MAX_UNIT mirrors Amoeba's Tor default."
        ),
    }
    cfg_path = os.path.join(amoeba_root, 'config', 'iscx_data.json')
    with open(cfg_path, 'w') as fh:
        json.dump(config, fh, indent=4)
    print(f"\nWrote Amoeba config  →  {cfg_path}")

    print("\nDone.  To train Amoeba on ISCX data run, e.g.:")
    print("  python src/train_amoeba.py --data config/iscx_data.json "
          "--dis rf --action direction_limited")


if __name__ == '__main__':
    main()
