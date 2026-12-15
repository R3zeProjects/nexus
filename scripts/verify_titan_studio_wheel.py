"""Verify the frozen titan-a Studio launcher using a trusted installed wheel. Linux x86-64."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import http.client
import json
import os
import platform
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

LAUNCHER_BLOB = "1ef947749d2d73ce69f19c7042c7d99dfa2672b3"
VERSIONS = ("0.7.4", "0.8.51", "0.8.53")
EXTRAS = {"numpy": "2.5.5", "Pillow": "13.0.0", "scipy": "1.18.1"}
ROUTES = ("/api/health", "/", "/api/system", "/api/models")
LOCAL = "127.0.0.1"
LIMIT = 1024 * 1024
CHECK_TIMEOUT, START_TIMEOUT, ROUTE_TIMEOUT = 12.0, 15.0, 2.0


class NotRun(Exception):
    """Unsatisfied installation or confinement prerequisite."""


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def prereq(ok, reason):
    if not ok:
        raise NotRun(reason)


class _Argument(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]


def restrict_child_network():
    """Linux kernel rules persist across the launcher's exec. Inbound TCP remains allowed."""
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
        ctypes.POINTER(_Argument),
    ]
    lib.seccomp_rule_add_array.restype = ctypes.c_int
    allow, eperm, cmp_ne = 0x7FFF0000, 0x00050000 | errno.EPERM, 1
    ctx = lib.seccomp_init(allow)
    need(ctx, "cannot_init_network_guard")

    def deny(name, condition=None):
        syscall = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
        need(syscall >= 0, "missing_guard_rule:" + name)
        p = ctypes.pointer(condition) if condition is not None else None
        need(lib.seccomp_rule_add_array(ctx, eperm, syscall, int(p is not None), p) == 0,
             "cannot_add_guard_rule:" + name)

    try:
        # Socket replies on an already accepted connection still work: the
        # destination argument of send/sendall is NULL. No outbound connects,
        # explicit datagram addresses, other socket families or io_uring.
        for name in ("connect", "sendmsg", "sendmmsg", "io_uring_setup", "setsid", "setpgid"):
            deny(name)
        deny("sendto", _Argument(4, cmp_ne, 0, 0))
        deny("socket", _Argument(0, cmp_ne, socket.AF_INET, 0))
        need(lib.seccomp_load(ctx) == 0, "cannot_load_network_guard")
    finally:
        lib.seccomp_release(ctx)


_GUARDED = r"""
import os, runpy, sys
gate_file, action, *argv = sys.argv[1:]
gate = runpy.run_path(gate_file)
gate["restrict_child_network"]()
if action == "proof":
    # Prove the block survived exec; challenge only an explicitly local target.
    os.execv(sys.executable,[sys.executable,"-IB","-c",gate["_PROOF"],*argv])
if action != "launch":
    raise ValueError("unexpected guarded action")
sys.argv = argv
runpy.run_path(argv[0],run_name="__main__")
"""

_PROOF = r"""
import errno, json, socket, sys
tcp_port,udp_port=map(int,sys.argv[1:])
def denied(action):
    try:
        action()
    except OSError as exc:
        return exc.errno==errno.EPERM
    return False
with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as tcp:
    tcp.settimeout(.3)
    blocked_tcp=denied(lambda:tcp.connect(("127.0.0.1",tcp_port)))
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as udp:
    blocked_datagram=denied(lambda:udp.sendto(b"synthetic-local-guard",("127.0.0.1",udp_port)))
print(json.dumps({"tcp_connect_denied":blocked_tcp,"addressed_datagram_denied":blocked_datagram}))
raise SystemExit(not (blocked_tcp and blocked_datagram))
"""


def regular(path):
    try:
        item = path.lstat()
    except FileNotFoundError as exc:
        raise NotRun("input_file_missing") from exc
    prereq(stat.S_ISREG(item.st_mode), "nonregular_input")
    return item


def trusted_launcher(path):
    regular(path)
    body = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(body)}\0".encode()+body,usedforsecurity=False).hexdigest()
    prereq(blob == LAUNCHER_BLOB, "launcher_blob_mismatch")
    return blob


def extras_state(installed, phase):
    dependencies = {}
    for name, pin in EXTRAS.items():
        try:
            d = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            prereq(phase == "minimal", "extras_not_installed:" + name)
            dependencies[name] = {"version":None,"state":"missing"}
            continue
        prereq(phase == "loopback" and d.version == pin, "unexpected_extras_pin:" + name)
        prefix = Path(d.locate_file("")).resolve()
        prereq(prefix == installed, "extras_from_unexpected_environment")
        # Generated console-script shebangs and installation metadata are not
        # wheel payload. Compare all recorded package files inside site-packages.
        inventory = {}
        for file in d.files or ():
            path = prefix / file
            if (not path.resolve().is_relative_to(prefix) or path.suffix == ".pyc"
                or any(part.endswith(".dist-info") for part in file.parts)):
                continue
            prereq(regular(path).st_nlink == 1, "shared_extra_payload_file")
            inventory[str(file)] = hashlib.sha256(path.read_bytes()).hexdigest()
        prereq(inventory, "empty_extra_payload")
        digest = hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest()
        dependencies[name]={"version":pin,"state":"pinned","files":len(inventory),"payload_sha256":digest}
    return dependencies


def attest(wheel, pin, version, phase):
    prereq(sys.flags.isolated and sys.flags.dont_write_bytecode and sys.prefix != sys.base_prefix,
           "use_venv_python_-IB")
    prereq(wheel.name == f"nexus_simple-{version}-py3-none-any.whl", "wheel_filename")
    regular(wheel)
    raw = wheel.read_bytes()
    prereq(hashlib.sha256(raw).hexdigest() == pin, "wheel_hash_mismatch")
    d = metadata.distribution("nexus_simple")
    installed = Path(d.locate_file("")).resolve()
    prereq(installed.is_relative_to(Path(sys.prefix).resolve()) and d.version == version,
           "installed_version_or_origin")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        meta = f"nexus_simple-{version}.dist-info/METADATA"
        prereq(len(names)==len(set(names)) and meta in names and z.testzip() is None, "malformed_wheel")
        payload=[x for x in names if ".dist-info/" not in x]
        prereq({"nexus_studio/__main__.py","nexus_studio/__init__.py"} <= set(payload), "studio_not_in_wheel")
        manifest = {}
        for name in [meta,*payload]:
            item=installed/name
            prereq(item.resolve().is_relative_to(installed) and regular(item).st_nlink==1,
                   "installed_payload_not_private")
            data=item.read_bytes()
            prereq(data==z.read(name),"installed_payload_mismatch")
            manifest[name]=hashlib.sha256(data).hexdigest()
    return {"version":version,"sha256":pin,"payload_files":len(payload),
            "payload_sha256":hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
            "extras":extras_state(installed,phase)}


def guard_env(root):
    env={k:v for k,v in os.environ.items()
         if not k.startswith(("PYTHON","XDG_","NEXUS_","STUDIO_","UVICORN_","LD_","DYLD_"))
         and not k.lower().endswith("_proxy") and k not in ("BROWSER","VIRTUAL_ENV","DISPLAY")}
    env.update(HOME=str(root/"home"),USERPROFILE=str(root/"home"),TMPDIR=str(root/"tmp"),
               XDG_CACHE_HOME=str(root/"home"/"cache"),XDG_CONFIG_HOME=str(root/"home"/"config"),
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
               NO_PROXY="127.0.0.1,localhost",NO_COLOR="1")
    return env


def shutdown(proc):
    phases=((signal.SIGINT,3.0),(signal.SIGTERM,2.0),(signal.SIGKILL,2.0))
    action="already_exited"
    for sig, timeout in phases:
        try:
            os.killpg(proc.pid,0)
        except ProcessLookupError:
            break
        try:
            os.killpg(proc.pid,sig)
        except ProcessLookupError:
            break
        action=sig.name
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            try:
                os.killpg(proc.pid,0)
            except ProcessLookupError:
                break
            time.sleep(.025)
    else:
        try:
            os.killpg(proc.pid,0)
        except ProcessLookupError:
            pass
        else:
            raise ValueError("process_group_cleanup_unverified")
    return {"exit":proc.wait(timeout=1),"signal":action,"process_group_gone":True}


def read_log(log, base):
    log.seek(0)
    return log.read(16000).decode("utf-8","replace").replace(str(base),"<scratch>").replace(sys.prefix,"<venv>")


@contextmanager
def managed(base, args):
    gate=Path(__file__).resolve()
    command=[sys.executable,"-IB","-X","utf8","-c",_GUARDED,str(gate),*map(str,args)]
    with tempfile.TemporaryFile(dir=base/"tmp") as out, tempfile.TemporaryFile(dir=base/"tmp") as err:
        proc=subprocess.Popen(command,cwd=base,env=guard_env(base),stdout=out,stderr=err,
                              stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)
        cleanup={}
        try:
            yield proc,out,err,cleanup
        finally:
            cleanup.update(shutdown(proc))
            cleanup.update(stdout=read_log(out,base),stderr=read_log(err,base))


def invoke(base, args, journal, name):
    with managed(base,args) as (proc,out,err,result):
        try:
            proc.wait(timeout=CHECK_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise ValueError("timed_out:" + name)
    journal[name]=result
    return result


@contextmanager
def loopback_socket():
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.bind((LOCAL,0))
        sock.listen(1)
        yield sock.getsockname()[1]


def listener_rows(text,inodes,family):
    results=[]
    for line in text.splitlines()[1:]:
        fields=line.split()
        if len(fields)>9 and fields[3]=="0A" and fields[9] in inodes:
            results.append((family,fields[1]))
    return results


def child_listeners(pid):
    root=Path("/proc")/str(pid)
    ids=set()
    for fd in (root/"fd").iterdir():
        try:
            s=os.readlink(fd)
        except FileNotFoundError:
            continue
        if s.startswith("socket:[") and s.endswith("]"):
            ids.add(s[8:-1])
    rows=[]
    for name in ("tcp","tcp6"):
        try:
            rows.extend(listener_rows((root/"net"/name).read_text(),ids,name))
        except FileNotFoundError:
            if name=="tcp":
                raise
    return rows


def wait_owned_listener(proc,port):
    expected=[("tcp",f"0100007F:{port:04X}")]
    deadline=time.monotonic()+START_TIMEOUT
    while time.monotonic()<deadline:
        need(proc.poll() is None,"studio_exited_before_listener")
        listeners=child_listeners(proc.pid)
        if listeners:
            need(listeners==expected,"unexpected_listener_address_or_port")
            return
        time.sleep(.05)
    raise ValueError("local_listener_timeout")


def fetch_local(port,route,timeout):
    need(route in ROUTES,"unexpected_http_path")
    # http.client uses the literal IPv4 address, not proxies or redirects.
    conn=http.client.HTTPConnection(LOCAL,port,timeout=timeout)
    try:
        conn.request("GET",route,headers={"Connection":"close"})
        res=conn.getresponse()
        payload=res.read(LIMIT+1)
        need(res.status==200 and 0<len(payload)<=LIMIT,"bad_http_response:"+route)
        content_type=(res.getheader("Content-Type") or "").split(";")[0]
        if route=="/":
            need(content_type=="text/html","expected_html")
        else:
            decoded=json.loads(payload)
            need(isinstance(decoded,(dict,list)),"expected_json")
            if route=="/api/health":
                need(isinstance(decoded,dict) and decoded.get("ok") is True,"health_not_ok")
        return {"status":res.status,"content_type":content_type}
    finally:
        conn.close()


def launch(base, launcher, workspace, data, journal):
    def arguments(port):
        return ("launch",launcher,"--no-browser","--workspace",workspace,"--data-dir",data,"--port",port)
    with loopback_socket() as port:
        blocked=invoke(base,arguments(port),journal,"occupied_port")
        need(blocked["exit"]==1 and "--port" in blocked["stderr"] and not data.exists(),
             "occupied_port_not_refused_cleanly")
    # Obtain an ephemeral port; the launcher checks it again. The subsequent
    # PID/socket check prevents probing an unrelated process in a port race.
    with loopback_socket() as port:
        pass
    with managed(base,arguments(port)) as (proc,_,__,result):
        wait_owned_listener(proc,port)
        report={}
        deadline=time.monotonic()+len(ROUTES)*ROUTE_TIMEOUT
        for route in ROUTES:
            remaining=min(ROUTE_TIMEOUT,deadline-time.monotonic())
            need(remaining>0,"http_deadline")
            report[route]=fetch_local(port,route,remaining)
        config=json.loads((data/"config.json").read_text())
        need(config["host"]==LOCAL and config["port"]==port
             and Path(config["workspace_dir"]).resolve()==workspace,"studio_configuration_wrong")
    journal["launch"]=result
    need(result["exit"]==0 and result["signal"]=="SIGINT" and result["process_group_gone"],
         "studio_not_gracefully_stopped")
    return {"routes":report,"localhost_listener_owned_by_child":True,"workspace_match":True,
            "occupied_port_exit":blocked["exit"],"exit_on_interrupt":result["exit"],"process_group_gone":True}


def exercise(base,launcher,version,phase,report):
    workspace=base/"Синтетический проект"
    data=base/"Синтетические данные"
    for directory in (workspace,base/"tmp",base/"home"):
        directory.mkdir(mode=0o700)
    before={str(p.relative_to(base)) for p in base.rglob("*")}
    journal=report["commands"]={}
    with loopback_socket() as tcp, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as udp:
        udp.bind((LOCAL,0))
        check=invoke(base,("proof",tcp,udp.getsockname()[1]),journal,"egress_guard_after_exec")
        prereq(check["exit"]==0,"kernel_outbound_confinement_unavailable")
        prereq(json.loads(check["stdout"])=={"tcp_connect_denied":True,"addressed_datagram_denied":True},
               "kernel_outbound_confinement_unverified")
    report["egress_guard"]={"blocked_outbound_tcp_and_addressed_datagrams_after_exec":True,
                            "probe_targets":"test-owned loopback TCP and UDP sockets only",
                            "nonlocal_addresses_contacted":False}
    help_result=invoke(base,("launch",launcher,"--help"),journal,"help")
    need(help_result["exit"]==0 and "--check" in help_result["stdout"], "help_failed")
    result=invoke(base,("launch",launcher,"--check","--json","--workspace",workspace,
                        "--data-dir",data),journal,"check")
    got=json.loads(result["stdout"])
    ready=phase=="loopback"
    need(got.get("version")==version and got.get("ready") is ready and result["exit"]==int(not ready),
         "preflight_unexpected")
    expected={name:(EXTRAS[name],"ok") if ready else (None,"missing") for name in EXTRAS}
    actual={entry["name"]:(entry["version"],entry["status"]) for entry in got["dependencies"]}
    need(actual==expected and len(got["dependencies"])==len(expected),"preflight_dependency_mismatch")
    if not ready:
        need(got.get("reason")=="studio_dependencies","missing_extras_not_reported")
    need(before=={str(p.relative_to(base)) for p in base.rglob("*")},"preflight_wrote_files")
    report["preflight"]={"help_exit":help_result["exit"],"check_exit":result["exit"],
                         "ready":ready,"dependencies":got["dependencies"],"no_files_written":True}
    if ready:
        report["launch"]=launch(base,launcher,workspace,data,journal)
    else:
        report["launch"]="NOT RUN: expected missing extras"


def utc():
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--version",choices=VERSIONS,required=True)
    parser.add_argument("--phase",choices=("minimal","loopback"),required=True)
    args=parser.parse_args(argv)
    product="Hero" if args.version=="0.7.4" else "Titan"
    report={"gate":"T-A-STUDIO-WHEEL-GATE","phase":args.phase,"started_utc":utc(),"result":"FAIL",
            "build_label":f"{product} {args.version}"}
    try:
        prereq(sys.platform=="linux" and platform.machine()=="x86_64","requires_linux_x86_64")
        launcher=Path(__file__).resolve().with_name("launch_titan_studio.py")
        report["launcher_git_blob"]=trusted_launcher(launcher)
        before=report["installed"]=attest(args.wheel,args.sha256,args.version,args.phase)
        with tempfile.TemporaryDirectory(prefix="titan-studio-wheel-") as work:
            scratch=Path(work).resolve()
            exercise(scratch,launcher,args.version,args.phase,report)
        need(not scratch.exists(),"temporary_root_not_cleaned")
        need(attest(args.wheel,args.sha256,args.version,args.phase)==before,"installed_payload_changed")
        report.update(result="PASS",temporary_root_removed=True,installed_payload_unchanged=True)
    except (NotRun, metadata.PackageNotFoundError, zipfile.BadZipFile) as exc:
        report.update(result="NOT RUN",reason=str(exc) if type(exc) is NotRun else type(exc).__name__)
    except (ValueError,TypeError,KeyError,OSError,RuntimeError,subprocess.SubprocessError,http.client.HTTPException) as exc:
        report["reason"]=str(exc) if type(exc) is ValueError else type(exc).__name__
    report["finished_utc"]=utc()
    print(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True))
    return {"PASS":0,"FAIL":1,"NOT RUN":3}[report["result"]]


if __name__=="__main__":
    raise SystemExit(main())
