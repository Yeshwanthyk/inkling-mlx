"""Sample one local inference process and end this experiment if macOS enters critical pressure."""
import ctypes
import os
import signal
import sys
import time
from pathlib import Path
pidfile = Path(sys.argv[1])
for _ in range(60):
    if pidfile.is_file():
        break
    time.sleep(1)
pid = int(pidfile.read_text())
lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
info = (ctypes.c_uint64 * 20)()  # rusage_info_v2, including the 16-byte UUID
pressure = ctypes.c_int()
size = ctypes.c_size_t(ctypes.sizeof(pressure))
print("epoch,process_footprint_gb,memory_pressure", flush=True)
while lib.proc_pid_rusage(pid, 2, ctypes.byref(info)) == 0:
    if lib.sysctlbyname(b"kern.memorystatus_vm_pressure_level",ctypes.byref(pressure),ctypes.byref(size),None,0):
        raise OSError("could not read macOS memory pressure")
    print(f"{time.time():.3f},{info[9]/1e9:.3f},{pressure.value}", flush=True)
    if pressure.value >= 4:
        os.kill(pid, signal.SIGTERM)
        break
    time.sleep(2)
