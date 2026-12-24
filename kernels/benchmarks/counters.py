"""Join Nsight Compute --page raw --csv output to complete operator commands."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

READ='dram__bytes_read.sum'
WRITE='dram__bytes_write.sum'
TIME='gpu__time_duration.sum'
DRAM='dram__throughput.avg.pct_of_peak_sustained_elapsed'
SM='sm__throughput.avg.pct_of_peak_sustained_elapsed'
METRICS=','.join((READ,WRITE,TIME,DRAM,SM))


def aggregate(records,source,*,include_duration=False):
    # ncu 2023.1 includes status/warning lines in the same --log-file.
    # Keep the unmodified report alongside this derived per-projection view.
    reader=csv.DictReader(line for line in source if not line.startswith('=='))

    units=next(reader)
    if (units[READ]!='byte' or units[WRITE]!='byte' or units[TIME] not in ('ns','nsecond')
            or units[DRAM]!='%' or units[SM]!='%'):
        raise ValueError('Use --page raw --csv --print-units base')
    groups=defaultdict(list)
    seen=set()
    for row in reader:
        launch=(row.get('Process ID'),row['ID'])
        if launch in seen:
            raise ValueError('Duplicate kernel in Nsight report')
        seen.add(launch)
        for key in (READ,WRITE,TIME,DRAM,SM):
            x=float(row[key].replace(',',''))
            if (not math.isfinite(x) or x<0 or (key==TIME and x==0)
                    or (key in (READ,WRITE) and not x.is_integer())):
                raise ValueError('Invalid Nsight metric '+key)
            row[key]=x
        groups[row['Kernel Name'].split('/',1)[0]].append(row)
    # A device copy can be issued without launching an SM kernel. Nsight
    # Compute then has no row for the NVTX range. Keep its timing separate
    # and leave its hardware metrics unknown. All other ranges are required.
    labels={r['counter'] for r in records}
    copies={r['counter'] for r in records
            if r.get('kind')=='export' and r.get('method')=='copy'}
    if len(labels)!=len(records) or not (labels-copies <= set(groups) <= labels):
        raise ValueError('Mismatched or repeated NVTX ranges')
    joined=[]
    for r in records:
        launches=groups[r['counter']]
        if not launches:
            joined.append(dict(r,kernels=0,dram_read=None,dram_write=None,
                               dram_pct=None,sm_pct=None))
            if include_duration:
                joined[-1]['profile_ns']=None
                joined[-1]['reductions']=0
            continue
        time=sum(z[TIME] for z in launches)
        def weighted(key):
            return sum(z[TIME]*z[key] for z in launches)/time
        joined.append(dict(r,kernels=len(launches),
                           dram_read=sum(int(z[READ]) for z in launches),
                           dram_write=sum(int(z[WRITE]) for z in launches),
                           dram_pct=weighted(DRAM),sm_pct=weighted(SM)))
        if include_duration:
            joined[-1]['profile_ns']=time
            # Small cuBLAS projections may launch a second kernel per model.
            joined[-1]['reductions']=sum('splitKreduce_kernel' in z['Kernel Name'] for z in launches)
    return joined


if __name__=='__main__':
    if len(sys.argv)==1:
        print(METRICS)
    else:
        labels,csvfile,dest=map(Path,sys.argv[1:])
        with csvfile.open() as f:
            out=aggregate([json.loads(l) for l in labels.read_text().splitlines()],f)
        dest.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in out))
