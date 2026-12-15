"""
vcd2saif.py - turns the VCD of tb/activity_v3.py into a SAIF file (switching activity) for Genus (Phase 6).

For every recorded signal bit: T0 / T1 / TX = time at 0 / 1 / unknown (ns), TC = number of 0<->1 changes,
over the recorded window ($dumpon to $dumpoff). Icarus does not record memory arrays, so the contents of
every emg_tp_ram (mem[addr][bit]) are rebuilt from the memory's own ports: at each rising clock edge with
we = 1, mem[waddr] <= wdata, exactly as in emg_tp_ram.v. Generate blocks (begin scopes such as g_bank[0])
are folded into the names the way Genus names them (g_bank[0].u_bank_ram).

  python3 tb/vcd2saif.py activity.vcd activity.saif [top_name]
The SAIF holds one instance, tb/u_top (= emg_top); in Genus: read_saif -instance tb/u_top activity.saif
"""
import sys
import time
from collections import defaultdict

RAM_PORTS = ("we", "waddr", "wdata", "clk")
# words of every emg_tp_ram (by instance name), so that words NOT written in the window are listed too
# (with 0 toggles): the weights, biases and normalisation are fixed while the chip runs
RAM_DEPTH = {"u_w_mem": 520, "u_norm_mem": 40, "u_b_mem": 13, "u_bank_ram": 8, "u_hist_ram": 8, "u_mem": 8,
             "u_xq": 40, "u_xq_mac": 40, "u_xr": 40}


class Bits:
    """Per-bit statistics of one signal (or one memory word)."""
    __slots__ = ("w", "val", "known", "last", "t0", "t1", "tx", "tc")

    def __init__(self, w, t):
        self.w = w
        self.val = 0
        self.known = 0           # bit i known (0/1) when set
        self.last = [t] * w
        self.t0 = [0] * w
        self.t1 = [0] * w
        self.tx = [0] * w
        self.tc = [0] * w

    def set(self, val, known, t):
        changed = (self.val ^ val) | (self.known ^ known)
        changed &= (1 << self.w) - 1
        if not changed:
            return
        toggles = (self.val ^ val) & self.known & known
        i = 0
        while changed:
            if changed & 1:
                dt = t - self.last[i]
                if (self.known >> i) & 1:
                    if (self.val >> i) & 1:
                        self.t1[i] += dt
                    else:
                        self.t0[i] += dt
                else:
                    self.tx[i] += dt
                self.last[i] = t
                if (toggles >> i) & 1:
                    self.tc[i] += 1
            changed >>= 1
            i += 1
        self.val, self.known = val, known

    def close(self, t):
        for i in range(self.w):
            dt = t - self.last[i]
            if (self.known >> i) & 1:
                if (self.val >> i) & 1:
                    self.t1[i] += dt
                else:
                    self.t0[i] += dt
            else:
                self.tx[i] += dt
            self.last[i] = t


def parse_value(s, w):
    """VCD value string (without the leading 'b') -> (value, known mask), left-extended per VCD rules."""
    if len(s) < w:
        s = (s[0] if s[0] in "xXzZ" else "0") * (w - len(s)) + s
    s = s[-w:]
    if "x" not in s and "z" not in s and "X" not in s and "Z" not in s:
        return int(s, 2), (1 << w) - 1
    val = known = 0
    for ch in s:
        val <<= 1
        known <<= 1
        if ch == "1":
            val |= 1
            known |= 1
        elif ch == "0":
            known |= 1
    return val, known


def main():
    vcd, out = sys.argv[1], sys.argv[2]
    t_start = time.time()
    scope = []                       # (kind, name)
    sigs = {}                        # id -> (path tuple, name, width, Bits)
    by_id = defaultdict(list)        # id -> [keys] (aliases share one id)
    stats = {}                       # key (path, name) -> Bits
    ids_of = {}                      # (path, name) -> id
    tscale = None
    f = open(vcd, "r", buffering=1 << 22)
    # ---------------------------------------------------------------- header
    for line in f:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "$timescale":
            rest = " ".join(tok[1:]).replace("$end", "").strip()
            if not rest:
                rest = next(f).strip()
            tscale = rest
        elif tok[0] == "$scope":
            scope.append((tok[1], tok[2]))
        elif tok[0] == "$upscope":
            scope.pop()
        elif tok[0] == "$var":
            # parameters are constants, and functions / tasks are not hardware instances: skip them
            if tok[1] == "parameter" or any(kind in ("function", "task") for kind, _ in scope):
                continue
            if tok[4].startswith("\\"):        # array words come as escaped names (\\y1s[0]): plain name
                tok[4] = tok[4][1:]
            w, vid, name = int(tok[2]), tok[3], tok[4]
            if len(tok) > 6 and tok[5].startswith("["):
                name += tok[5]           # keep the range only to know the lsb
            path = tuple(scope)
            key = (path, tok[4])
            by_id[vid].append(key)
            ids_of[key] = vid
            if vid not in sigs:
                sigs[vid] = (path, tok[4], w, None)
        elif tok[0] == "$enddefinitions":
            break
    unit_ns = {"1ns": 1, "1ps": 1e-3, "10ps": 1e-2, "100ps": 1e-1, "1fs": 1e-6}.get(tscale.replace(" ", ""), None)
    if unit_ns is None:
        raise SystemExit(f"unknown timescale {tscale}")
    # the clock and the memories
    clk_id = None
    rams = {}                         # ram scope path -> dict(port -> id), words
    for vid, (path, name, w, _) in sigs.items():
        if name == "clk_sys" and path and path[-1][1] == "u_top":
            clk_id = vid
    for keys in by_id.values():
        for (path, name) in keys:
            if name in RAM_PORTS and path:
                rams.setdefault(path, {})[name] = ids_of[(path, name)]
    rams = {p: d for p, d in rams.items() if all(k in d for k in RAM_PORTS)}
    print(f"{len(sigs)} signals, {len(rams)} memories, clock id {clk_id!r}, timescale {tscale}", flush=True)
    # ---------------------------------------------------------------- value changes
    cur = {}                          # id -> (val, known) current value, for the memory model
    t = None
    t_on = t_off = None
    on = False
    pending = []
    mem = defaultdict(dict)           # ram path -> addr -> Bits

    def apply(tnow):
        nonlocal on
        if not pending:
            return
        # rising clock edge in this time step: memories write with the values BEFORE the step
        if on and clk_id is not None:
            for vid, v in pending:
                if vid == clk_id and v == (1, 1) and cur.get(clk_id, (0, 1)) == (0, 1):
                    for path, ports in rams.items():
                        we = cur.get(ports["we"])
                        if we is None or we != (1, 1):
                            continue
                        a, ak = cur.get(ports["waddr"], (0, 0))
                        d, dk = cur.get(ports["wdata"], (0, 0))
                        wd = sigs[ports["wdata"]][2]
                        aw = sigs[ports["waddr"]][2]
                        if ak != (1 << aw) - 1:
                            continue
                        word = mem[path].get(a)
                        if word is None:
                            word = mem[path][a] = Bits(wd, t_on)
                        word.set(d, dk, tnow)
                    break
        for vid, v in pending:
            cur[vid] = v
            if on:
                b = sigs[vid][3]
                b.set(v[0], v[1], tnow)
        pending.clear()

    n = 0
    for line in f:
        c = line[0]
        if c == "#":
            tn = int(line[1:]) * unit_ns
            apply(t if t is not None else tn)
            t = tn
            continue
        if c == "$":
            if line.startswith("$dumpon"):
                apply(t)
                on = True
                t_on = t
                for vid, (path, name, w, _) in list(sigs.items()):
                    sigs[vid] = (path, name, w, Bits(w, t))
                    v = cur.get(vid)
                    if v is not None:
                        sigs[vid][3].set(v[0], v[1], t)
            elif line.startswith("$dumpoff"):
                apply(t)
                t_off = t
                break
            continue
        if c in "01xXzZ":
            vid = line[1:].strip()
            if vid not in sigs:              # a skipped parameter or function variable
                continue
            w = sigs[vid][2]
            v = (1, 1) if c == "1" else (0, 1) if c == "0" else (0, 0)
            if w > 1:
                v = (v[0] * ((1 << w) - 1), v[1] * ((1 << w) - 1)) if c in "01" else (0, 0)
            pending.append((vid, v))
        elif c in "bB":
            s, vid = line[1:].split()
            if vid in sigs:
                pending.append((vid, parse_value(s, sigs[vid][2])))
        n += 1
        if n % 5_000_000 == 0:
            print(f"  {n / 1e6:.0f} M changes, t = {t / 1e6:.0f} ms", flush=True)
    if t_off is None:
        apply(t)
        t_off = t
    f.close()
    dur = t_off - t_on
    for vid, (path, name, w, b) in sigs.items():
        b.close(t_off)
    for path, ports in rams.items():
        depth = RAM_DEPTH.get(path[-1][1])
        if depth is None:
            print(f"  memory {'/'.join(nm for _, nm in path)}: depth unknown, only written words listed")
            continue
        wd = sigs[ports["wdata"]][2]
        for a in range(depth):
            if a not in mem[path]:
                mem[path][a] = Bits(wd, t_on)        # never written in the window: constant
    for words in mem.values():
        for b in words.values():
            b.close(t_off)
    # ---------------------------------------------------------------- write SAIF
    # tree: instance path (folded) -> list of (net name, Bits, bit index, lsb)
    def fold(path):
        """VCD scope path below u_top -> Genus instance path; begin blocks join the next name with '.'"""
        names, prefix = [], ""
        for kind, nm in path:
            if kind == "begin":
                prefix += nm + "."
            else:
                names.append(prefix + nm)
                prefix = ""
        return tuple(names), prefix

    tree = defaultdict(list)
    for vid, (path, name, w, b) in sigs.items():
        i = next((k for k, (kind, nm) in enumerate(path) if nm == "u_top"), None)
        if i is None:
            continue
        inst, prefix = fold(path[i + 1:])
        for key in by_id[vid]:
            kp, kn = key
            ki = next((k for k, (kind, nm) in enumerate(kp) if nm == "u_top"), None)
            if ki is None:
                continue
            kinst, kpre = fold(kp[ki + 1:])
            tree[kinst].append((kpre + kn, b))
    for path, words in mem.items():
        i = next((k for k, (kind, nm) in enumerate(path) if nm == "u_top"), None)
        inst, prefix = fold(path[i + 1:])
        for a, b in words.items():
            tree[inst].append((f"mem[{a}]", b))

    def esc(s):
        return s.replace("[", "\\[").replace("]", "\\]").replace(".", "\\.")

    def net_lines(entries, ind):
        out = []
        for name, b in sorted(entries, key=lambda e: e[0]):
            for i in range(b.w):
                nm = esc(name) if b.w == 1 else esc(f"{name}[{i}]")
                out.append(f"{ind}({nm} (T0 {int(b.t0[i])}) (T1 {int(b.t1[i])}) (TX {int(b.tx[i])}) "
                           f"(TC {b.tc[i]}) (IG 0))")
        return out

    children = defaultdict(set)
    for inst in tree:
        for k in range(len(inst)):
            children[inst[:k]].add(inst[k])

    lines = ["(SAIFILE", '(SAIFVERSION "2.0")', '(DIRECTION "backward")', '(DESIGN )',
             f'(DATE "{time.strftime("%a %b %d %H:%M:%S %Y")}")', '(VENDOR "BTP sEMG chip v3")',
             '(PROGRAM_NAME "tb/vcd2saif.py")', '(VERSION "1.0")', "(DIVIDER / )", "(TIMESCALE 1 ns)",
             f"(DURATION {int(dur)})", "(INSTANCE tb", "  (INSTANCE u_top"]

    def emit(inst, ind):
        if tree.get(inst):
            lines.append(f"{ind}(NET")
            lines.extend(net_lines(tree[inst], ind + "  "))
            lines.append(f"{ind})")
        for ch in sorted(children.get(inst, ())):
            lines.append(f"{ind}(INSTANCE {esc(ch)}")
            emit(inst + (ch,), ind + "  ")
            lines.append(f"{ind})")

    emit((), "    ")
    lines += ["  )", ")", ")"]
    with open(out, "w") as g:
        g.write("\n".join(lines) + "\n")
    nbits = sum(b.w for v in sigs.values() for b in [v[3]])
    mbits = sum(b.w for words in mem.values() for b in words.values())
    tog = sum(sum(b.tc) for v in sigs.values() for b in [v[3]]) + sum(sum(b.tc) for w in mem.values() for b in w.values())
    print(f"window {t_on / 1e6:.1f} -> {t_off / 1e6:.1f} ms ({dur / 1e6:.1f} ms); {nbits} signal bits + {mbits} "
          f"memory bits ({sum(len(w) for w in mem.values())} words, {sum(1 for w in mem.values() for b in w.values() if sum(b.tc))} with writes); {tog} toggles; "
          f"{len(lines)} SAIF lines -> {out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
