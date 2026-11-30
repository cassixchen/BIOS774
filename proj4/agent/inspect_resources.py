"""Inspect the execution host, not the Codex sandbox."""
import os, platform, shutil, subprocess
from pathlib import Path

def inspect_resources(path='.'):
    memory=None
    try:
        memory=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
    except (ValueError, OSError, AttributeError):
        if platform.system()=='Darwin':
            try: memory=int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True).strip())
            except (OSError, ValueError, subprocess.SubprocessError): pass
    import torch
    return dict(architecture=platform.machine(),cpu_count=os.cpu_count(),memory_bytes=memory,
                mps_available=torch.backends.mps.is_available(),cuda_available=torch.cuda.is_available(),
                disk_free_bytes=shutil.disk_usage(Path(path)).free)
