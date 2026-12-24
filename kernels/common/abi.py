"""Host mirrors of common/problem.cuh and tensor buffer checks."""
import ctypes as ct

PTR, INT = ct.c_void_p, ct.c_int


class Item(ct.Structure):
    _fields_ = [('delta', PTR), ('x', PTR), ('y', PTR), ('rows', INT), ('offset', INT)]


class Problem(ct.Structure):
    _fields_ = [('root', PTR), ('partial', PTR), ('packed_x', PTR),
                ('n', INT), ('d', INT), ('k', INT), ('rows', INT), ('order', INT),
                ('tile_n', INT), ('models', Item*8)]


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


def _stream(device):
    import torch
    if torch.cuda.current_device() != device.index:
        raise ValueError('Joint weights must be on the active CUDA device')
    return torch.cuda.current_stream().cuda_stream


def _check(rc):
    if rc:
        raise RuntimeError(f'Joint kernel launch status {rc}')
