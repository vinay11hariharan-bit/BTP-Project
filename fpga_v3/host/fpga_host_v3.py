"""
fpga_host_v3.py - the microcontroller and the data feed for the v3 FPGA bench (fpga_v3/rtl/emg_axi_v3.v).

The same code drives the simulation (fpga_v3/sim/test_fpga_v3.py, through a cocotb AXI driver) and the
PYNQ board (run_v3.py, through PYNQ's MMIO): only the "bus" object differs. A bus has
    async read(addr) -> int          async write(addr, value)          async write_block(addr, uint32 array)
(addresses are byte offsets inside the bench's 512 KB window).

What a run does, exactly as the microcontroller of the real system would:
  1. hold the chips in reset, set the number of boards, release the reset
  2. configure every board over its own CS line: the trial's writes (front end, {k, mu'}, the classifier,
     the ADS1299 setup bytes); read back C and K of every board
  3. fill the sample ring buffer, then arm the boards (core_en = 1): the others first, the head last
  4. keep the ring buffer filled while the chips run; read the decision log as it fills
  5. at the end: check the ADS1299 setup bytes every emulator received, the chips' status (no chain
     stall), and compare every decision with the golden model's
"""
import numpy as np

CTRL, STATUS, AVAIL, IDX, NDEC, ID, SPI, TX, RX, RING = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x20, 0x30, 0x40
CMDLOG, DECLOG, SAMPLES = 0x1000, 0x2000, 0x40000
BENCH_ID = 0x454D4733
STATUS_UNDERRUN, STATUS_SPI_BUSY, STATUS_DONE, STATUS_OVERLAP = 0x1, 0x2, 0x8, 0x10


class Bench:
    def __init__(self, bus, log=print):
        self.bus = bus
        self.log = log

    # ------------------------------------------------------------------ SPI, as the microcontroller
    async def spi(self, board, tx):
        """One SPI transfer to one board: the bytes of tx out, the same number in."""
        assert 1 <= len(tx) <= 16
        while (await self.bus.read(SPI)) & 1:
            pass
        b = list(tx) + [0] * (16 - len(tx))
        for i in range(4):
            await self.bus.write(TX + 4 * i, (b[4 * i] << 24) | (b[4 * i + 1] << 16) | (b[4 * i + 2] << 8) | b[4 * i + 3])
        await self.bus.write(SPI, len(tx) | (board << 8) | (1 << 16))
        while (await self.bus.read(SPI)) & 1:
            pass
        rx = []
        for i in range(4):
            v = await self.bus.read(RX + 4 * i)
            rx += [(v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF]
        return rx[:len(tx)]

    async def cfg_write(self, board, addr, value):
        v = int(value) & 0xFFFFFFFF
        await self.spi(board, [0x02, (addr >> 8) & 0x0F, addr & 0xFF, v >> 24, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF])

    async def cfg_read(self, board, addr):
        rx = await self.spi(board, [0x03, (addr >> 8) & 0x0F, addr & 0xFF, 0, 0, 0, 0, 0])
        return int.from_bytes(bytes(rx[4:8]), "big")

    # ------------------------------------------------------------------ samples
    @staticmethod
    def pack(codes16, split):
        """(T, electrodes) 16-bit codes -> (T, 12) words: board j's channel c in slot 8j + c, two slots per
        word (slot 2w in bits 31:16, 2w+1 in bits 15:0)."""
        T = len(codes16)
        slots = np.zeros((T, 24), np.uint32)
        e0 = 0
        for j, c in enumerate(split):
            slots[:, 8 * j:8 * j + c] = codes16[:, e0:e0 + c].astype(np.int64) & 0xFFFF
            e0 += c
        return ((slots[:, 0::2] << 16) | slots[:, 1::2]).astype(np.uint32)

    async def write_samples(self, words, first, n, ring):
        """Samples first .. first+n-1 (rows of words) into the ring (slot = sample mod ring, 16-word stride)."""
        s = first
        while s < first + n:
            slot = s % ring
            m = min(first + n - s, ring - slot)                 # up to the end of the ring
            block = np.zeros((m, 16), np.uint32)
            block[:, :12] = words[s:s + m]
            await self.bus.write_block(SAMPLES + 64 * slot, block.reshape(-1))
            s += m

    # ------------------------------------------------------------------ a whole run
    async def run(self, trial, split, poll=None):
        """Configure, arm, feed and collect. Returns a result dict. poll(): awaited between feed steps
        (the simulation lets time pass there; on the board it can sleep a little)."""
        name = "+".join(map(str, split))
        nb = len(split)
        assert await self.bus.read(ID) == BENCH_ID, "not the v3 bench (wrong bitstream?)"
        ring = 1 << await self.bus.read(RING)
        # 1. reset, boards, release
        await self.bus.write(CTRL, 0 | (nb << 1))
        await self.bus.write(AVAIL, 0)
        await self.bus.write(CTRL, 1 | (nb << 1))
        for _ in range(8):                                      # let the chips' reset synchronisers settle
            await self.bus.read(STATUS)
        # 2. configure every board over its own CS line
        for j in range(nb):
            w = trial[f"w_{name}_{j}"]
            for addr, val in w:
                await self.cfg_write(j, int(addr), int(val))
            want_k = int(w[w[:, 0] == 0x7E0][0, 1])
            c, k = await self.cfg_read(j, 0x7F0), await self.cfg_read(j, 0x7E0)
            assert c == split[j] and k == want_k, f"board {j}: read back C = {c}, K = {k}; wrote {split[j]}, {want_k}"
            self.log(f"board {j}: {len(w)} settings written over SPI; read back C = {c}, K = {k}")
        # 3. samples, then arm (the others first, the head last), with the decision read-out on
        words = self.pack(trial["codes16"], split)
        T = len(words)
        n = min(T, ring)
        await self.write_samples(words, 0, n, ring)
        written = n
        await self.bus.write(AVAIL, written)
        last = int(written == T) << 4
        await self.bus.write(CTRL, 1 | (nb << 1) | (1 << 3) | last)
        for j in range(nb - 1, -1, -1):
            await self.cfg_write(j, 0x7F1, 1)
        # 4. feed and collect
        decs, nread = [], 0
        while True:
            idx = await self.bus.read(IDX)
            if written < T and written - idx < ring // 2:       # refill half a ring at a time
                n = min(T - written, ring - (written - idx))
                await self.write_samples(words, written, n, ring)
                written += n
                await self.bus.write(AVAIL, written)
                if written == T:
                    last = 1 << 4
                    await self.bus.write(CTRL, 1 | (nb << 1) | (1 << 3) | last)
            nd = await self.bus.read(NDEC)
            while nread < nd:
                assert nd - nread <= 1024, "decision log overrun: read it more often"
                decs.append(await self.bus.read(DECLOG + 4 * (nread % 1024)))
                nread += 1
            st = await self.bus.read(STATUS)
            if st & STATUS_UNDERRUN:
                break
            if (st & STATUS_DONE) and nread >= len(trial["expected"]):
                break
            if poll is not None:
                await poll()
        # 5. stop and check
        status = await self.bus.read(STATUS)
        await self.bus.write(CTRL, 1 | (nb << 1) | last)         # decision read-out off
        chip_status = [await self.cfg_read(j, 0x7FA) for j in range(nb)]
        cmd_ok = []
        for j in range(nb):
            cnt = await self.bus.read(CMDLOG + 0x100 * j + 0x80)
            got = []
            for i in range((cnt + 3) // 4):
                v = await self.bus.read(CMDLOG + 0x100 * j + 4 * i)
                got += [(v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF]
            cmd_ok.append(got[:cnt] == [int(b) for b in trial["adc_setup"]])
        await self.bus.write(CTRL, 0 | (nb << 1))                # chips back in reset
        return compare(trial, decs, status, chip_status, cmd_ok, name)


def control_trial(trial, split):
    """Negative control: the same trial with ONE setting broken on the head (board 0): the bias of the row
    the golden model picks least often is set to 2^29, so the chips must now pick that row almost always.
    The run must then FAIL with many mismatches; if it passed, the comparison would be blind."""
    name = "+".join(map(str, split))
    rows, counts = np.unique(trial["expected"][:, 0], return_counts=True)
    K = int(trial[f"w_{name}_0"][trial[f"w_{name}_0"][:, 0] == 0x7E0][0, 1])
    seen = dict(zip(rows.tolist(), counts.tolist()))
    row = min(range(K), key=lambda r: seen.get(r, 0))
    t = dict(trial)
    w = t[f"w_{name}_0"].copy()
    hit = w[:, 0] == 0x400 + row
    assert hit.sum() == 1
    w[hit, 1] = 1 << 29
    t[f"w_{name}_0"] = w
    return t, row


def decode(word):
    """A decision log word -> (row, group, rest, confirmed group, pins confirmed group, pins rest, sample)."""
    return ((word >> 16) & 0xF, (word >> 20) & 0x7, (word >> 23) & 1, (word >> 24) & 0x7,
            (word >> 28) & 0x7, (word >> 27) & 1, word & 0xFFFF)


def compare(trial, decs, status, chip_status, cmd_ok, name):
    """Every decision against the golden model's, the pins against the register, and the checks."""
    exp = trial["expected"]
    got = [decode(w) for w in decs]
    n = min(len(got), len(exp))
    mism = [i for i in range(n) if tuple(got[i][:4]) != tuple(int(v) for v in exp[i])]
    pins_bad = [i for i in range(n) if (got[i][4], got[i][5]) != (got[i][3], got[i][2])]
    tg = trial["true_group"][:n]
    scored = [i for i in range(n) if tg[i] >= 0]
    res = dict(split=name, decisions=len(got), expected=len(exp), mismatches=len(mism),
               first_mismatch=(mism[0], got[mism[0]][:4], tuple(int(v) for v in exp[mism[0]])) if mism else None,
               pins_mismatch=len(pins_bad), underrun=bool(status & STATUS_UNDERRUN),
               overlap=bool(status & STATUS_OVERLAP), chain_stall=[bool(s & 0x80) for s in chip_status],
               adc_setup_ok=cmd_ok,
               group_accuracy=100.0 * np.mean([got[i][1] == tg[i] for i in scored]) if scored else float("nan"),
               confirmed_accuracy=100.0 * np.mean([got[i][3] == tg[i] for i in scored]) if scored else float("nan"))
    res["ok"] = (len(got) >= len(exp) and not mism and not pins_bad and not res["underrun"] and not res["overlap"]
                 and not any(res["chain_stall"]) and all(cmd_ok))
    return res
