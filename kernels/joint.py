"""One resident Direct12 + four U8S streams, tiled together for H20 decode."""
import ctypes as ct


def layout(n, d, root, deltas):
    """Return each literal region's (source start, destination start, byte count)."""
    if (n <= 0 or n % 16 or len(deltas) != 4
            or not (d == 4096 or (n == 4096 and d in (12288, 14336)))):
        raise ValueError('Expected four variants with D=4096 or a supported Down projection')
    z = n*d
    if root + sum(deltas) >= 2**31:
        raise ValueError('U8S 28-bit indices require a joint buffer below 2 GiB')
    dst = z*11//2
    regions = []
    for i, length in enumerate([root, *deltas]):
        src = z if i else z*3//2
        step = 8 if i else 16
        if not 0 <= length-src <= 2*z or (length-src) % step:
            raise ValueError('Invalid literal region size or alignment')
        regions.append((src, dst, length-src))
        dst += length-src
    return regions


def check_outputs(sources, outputs):
    """Inputs may be shared. No writable byte may alias any other buffer."""
    occupied = list(sources)
    for begin, end in outputs:
        if any(begin < hi and lo < end for lo, hi in occupied):
            raise ValueError('Outputs must be disjoint from weights, inputs and each other')
        occupied.append((begin, end))


def _span(t):
    begin = t.data_ptr()
    return begin, begin + t.numel()*t.element_size()


def tiling(n, k, d=4096, h=8):
    """Return reduction partitions and output width per block on H20."""
    if n == 4096 and k == 5 and h <= 4:
        if d == 4096:
            return 5, 64
        if d == 14336:
            return 4, 16
    if n == 6144:
        return 4, 16
    if n < 24576:
        return (6 if k == 4 else 5), 16
    return 1, (23 if n == 28672 else 20) * 16


def dense_reference(engine, weights, x, parts):
    """Outside timing only. Align the last dense partition using trailing zeroes."""
    pad = -weights[0].shape[1] % (32 * parts)
    if not pad:
        return engine.dense(weights, x, 1, parts)
    from torch.nn.functional import pad as zero_pad
    padded = [zero_pad(w, (0, pad)) for w in weights]
    inputs = [t.new_zeros((t.shape[0], t.shape[1]+pad)) for t in x]
    command = engine.dense(padded, inputs, 1, parts)

    def reference():
        # The caller may change X in place between graph replays.
        for src, dst in zip(x, inputs):
            dst[:, :-pad].copy_(src)
        return command()

    return reference


def plan(n, ids, rows, d=4096):
    """IDs 1..4 are slots in the offline bank, ID 0 is the optional base."""
    k = len(rows)
    if k not in (4, 5) or sorted(ids) != list(range(5-k, 5)):
        raise ValueError('Expected variants 1..4 exactly once, optionally with base 0')
    if min(rows) < 1 or max(rows) > 8:
        raise ValueError('Expected 1..8 tokens per model')
    height = 1 << (max(rows)-1).bit_length()
    parts, _ = tiling(n, k, d, height)
    return height, parts, sorted(range(k), key=lambda i: ids[i])


def _stream(device):
    import torch
    if torch.cuda.current_device() != device.index:
        raise ValueError('Joint weights must be on the active CUDA device')
    return torch.cuda.current_stream().cuda_stream


def _check(rc):
    if rc:
        raise RuntimeError(f'Joint kernel launch status {rc}')


class Joint:
    """Offline conversion. Only data and scalar descriptors survive the conversion."""
    def __init__(self, bank):
        import torch
        from engine import INT, PTR, Problem
        if bank.method != 'u8s' or bank.root_code != 32:
            raise ValueError('Expected a Direct12 base with U8S deltas')
        self.device = bank.engine.device
        streams = [bank.root, *bank.streams]
        for s in streams:
            if (s is None or s.device != self.device or s.dtype != torch.uint8
                    or s.ndim != 1 or not s.is_contiguous() or s.data_ptr() % 8):
                raise ValueError('Expected aligned contiguous U8S streams on one GPU')
        self.shape = n, d = bank.shape
        self.sizes = (bank.root.numel(), *bank.sizes)
        self.build = bank.engine.build
        regions = layout(n, d, self.sizes[0], self.sizes[1:])
        path = bank.engine.build / 'joint.so'
        if not path.is_file():
            raise ValueError('Build the H20 joint kernel with make joint')
        self.lib = lib = ct.CDLL(str(path))
        lib.gs_interleave.argtypes = [ct.POINTER(Problem), PTR, PTR]
        lib.gs_joint_restore.argtypes = [ct.POINTER(Problem), PTR]
        lib.gs_joint.argtypes = [ct.POINTER(Problem), INT, PTR]
        st = _stream(self.device)
        self.data = bank.root.new_empty(bank.size)
        src = Problem(root=bank.root.data_ptr(), n=n, d=d, k=4)
        for i, (buf, (start, dest, count)) in enumerate(zip(streams, regions)):
            # The caller can release the source layout after interleaving.
            buf.record_stream(torch.cuda.current_stream(self.device))
            if count:
                self.data[dest:dest+count].copy_(buf[start:])
            if i:
                src.models[i-1].delta = buf.data_ptr()
                src.models[i-1].offset = (dest-start)//8
        _check(lib.gs_interleave(ct.byref(src), self.data.data_ptr(), st))

    @property
    def size(self):
        return self.data.numel()

    def restore(self):
        """Diagnostic export only. Order is base, then the four variant slots."""
        import torch
        from engine import Problem
        n, d = self.shape
        p = Problem(root=self.data.data_ptr(), n=n, d=d, k=5)
        out = [torch.empty(self.shape, device=self.device, dtype=torch.bfloat16) for _ in range(5)]
        for i, y in enumerate(out):
            p.models[i].y = y.data_ptr()
        _check(self.lib.gs_joint_restore(ct.byref(p), _stream(self.device)))
        return out

    def prepare_decode(self, x, out=None, *, ids=None):
        """Prepare independent inputs in the caller's order. Only activations are packed on replay."""
        return JointCommand(self, x, out, ids)

    def prepare_subset(self, x, out=None, *, ids):
        """Use slot 0 alone or with any subset of slots 1..4 in caller order."""
        from subset import SubsetCommand
        return SubsetCommand(self, x, out, ids)


class JointCommand:
    unroll = 2

    def __init__(self, bank, x, out, ids):
        self.bank, self.x = bank, list(x)
        n, d = bank.shape
        k = len(self.x)
        if ids is None:
            ids = list(range(5-k, 5))
        rows = [a.size(0) if a.ndim == 2 else 0 for a in self.x]
        h, self.parts, order = plan(n, ids, rows, d)
        _, tile = tiling(n, k, d, h)
        self._bind(out, rows, h, order, tile, tile == 16, 4 if tile == 16 else 16)

    def _bind(self, out, rows, h, order, tile, pack, input_alignment):
        import torch
        from engine import Item, Problem
        bank, k = self.bank, len(rows)
        n, d = bank.shape
        self.out = [a.new_empty((m, n)) for a, m in zip(self.x, rows)] if out is None else out
        if len(self.out) != k:
            raise ValueError('Need one output per active model')
        for tensors, width in ((self.x, d), (self.out, n)):
            alignment = input_alignment if tensors is self.x else 4
            for t, m in zip(tensors, rows):
                if (t.shape != (m, width) or t.dtype != torch.bfloat16 or t.device != bank.device
                        or not t.is_contiguous() or t.data_ptr() % alignment):
                    raise ValueError('Expected aligned contiguous BF16 matrices on the weights device')
        check_outputs(map(_span, [bank.data, *self.x]), map(_span, self.out))
        self.packed_x = self.x[0].new_empty((k, h, d)) if pack else None
        self.scratch = 0 if self.packed_x is None else self.packed_x.numel()*2
        ptr = None if self.packed_x is None else self.packed_x.data_ptr()
        self.p = Problem(root=bank.data.data_ptr(), packed_x=ptr,
                         n=n, d=d, k=k, rows=sum(rows), tile_n=tile)
        for g, i in enumerate(order):
            self.p.models[g] = Item(None, self.x[i].data_ptr(), self.out[i].data_ptr(), rows[i], 0)

    def __call__(self):
        _check(self.bank.lib.gs_joint(ct.byref(self.p), self.parts, _stream(self.bank.device)))
        return self.out
