"""Unit cases for the standalone Studio wheel verifier; no installs, sockets or servers."""

import hashlib
import subprocess
from collections import defaultdict

import pytest

from scripts import verify_titan_studio_wheel as gate


def test_launcher_blob_and_nonregular_path_are_checked(tmp_path, monkeypatch):
    script = tmp_path / "launcher.py"
    source = b"synthetic launcher source"
    script.write_bytes(source)
    blob = hashlib.sha1(f"blob {len(source)}\0".encode()+source,usedforsecurity=False).hexdigest()
    monkeypatch.setattr(gate,"LAUNCHER_BLOB",blob)
    assert gate.trusted_launcher(script)==blob
    link = tmp_path / "link.py"
    try:
        link.symlink_to(script)
        nonregular = link
    except OSError:
        nonregular = tmp_path / "nonregular_dir"
        nonregular.mkdir()
    with pytest.raises(gate.NotRun, match="nonregular_input"):
        gate.trusted_launcher(nonregular)
    script.write_bytes(b"changed")
    with pytest.raises(gate.NotRun,match="launcher_blob_mismatch"):
        gate.trusted_launcher(script)


def test_children_get_isolated_home_and_no_proxy_or_injected_python(monkeypatch, tmp_path):
    for k in ("http_proxy","HTTPS_PROXY","ALL_PROXY","PYTHONPATH","LD_PRELOAD","DISPLAY"):
        monkeypatch.setenv(k,"outside")
    env=gate.guard_env(tmp_path)
    assert env["HOME"]==str(tmp_path/"home")
    assert env["TMPDIR"]==str(tmp_path/"tmp")
    assert env["NO_PROXY"]=="127.0.0.1,localhost"
    assert not any(k in env for k in ("http_proxy","HTTPS_PROXY","ALL_PROXY","PYTHONPATH","LD_PRELOAD","DISPLAY"))


def test_proc_listener_rows_ignore_unrelated_and_non_listening_entries():
    header = "sl local_address rem_address st tx tr retrnsmt uid timeout inode\n"
    text = header + (
        "0: 0100007F:8765 00000000:0000 0A 0 0 0 0 0 111\n"
        "1: 00000000:8765 00000000:0000 0A 0 0 0 0 0 999\n"
        "2: 0100007F:8888 00000000:0000 01 0 0 0 0 0 111\n"
    )
    assert gate.listener_rows(text,{"111"},"tcp")==[("tcp","0100007F:8765")]


def test_wait_verifies_child_owned_literal_loopback(monkeypatch):
    child=type("Child",(),{"pid":3133,"poll":lambda self:None})()
    monkeypatch.setattr(gate,"child_listeners",lambda pid:[("tcp","0100007F:8765")])
    gate.wait_owned_listener(child,0x8765)
    monkeypatch.setattr(gate,"child_listeners",lambda pid:[("tcp","00000000:8765")])
    with pytest.raises(ValueError,match="unexpected_listener"):
        gate.wait_owned_listener(child,0x8765)


def test_only_literal_local_bounded_http_and_health(monkeypatch):
    seen=defaultdict(list)
    status=[200]
    content=[b'{"ok":true}']
    class Response:
        @property
        def status(self):
            return status[0]
        def read(self,n):
            seen["limits"].append(n)
            return content[0]
        def getheader(self,name):
            assert name=="Content-Type"
            return "application/json; charset=utf-8"
    class Connection:
        def __init__(self,host,port,timeout):
            seen["connects"].append((host,port,timeout))
        def request(self,method,route,headers):
            seen["requests"].append((method,route))
            assert headers=={"Connection":"close"}
        def getresponse(self):
            return Response()
        def close(self):
            seen["closed"].append(True)
    monkeypatch.setattr(gate.http.client,"HTTPConnection",Connection)
    assert gate.fetch_local(8765,"/api/health",1)["status"]==200
    status[0]=302
    with pytest.raises(ValueError,match="bad_http_response"):
        gate.fetch_local(8765,"/api/models",1)
    status[0]=200
    content[0]=b'{"ok":false}'
    with pytest.raises(ValueError,match="health_not_ok"):
        gate.fetch_local(8765,"/api/health",1)
    with pytest.raises(ValueError,match="unexpected_http_path"):
        gate.fetch_local(8765,"https://outside.invalid/",1)
    assert seen["connects"]==[("127.0.0.1",8765,1)]*3
    assert seen["limits"]==[gate.LIMIT+1]*3 and len(seen["closed"])==3


def test_cleanup_starts_int_and_reaps_process_group(monkeypatch):
    events=[]
    class Process:
        pid=123
        alive=True
        def wait(self,timeout):
            if self.alive:
                raise subprocess.TimeoutExpired("synthetic",timeout)
            return 0
    p=Process()
    def killpg(pid,sig):
        assert pid==123
        if not p.alive:
            raise ProcessLookupError
        if sig:
            events.append(sig)
            p.alive=False
    monkeypatch.setattr(gate.os, "killpg", killpg, raising=False)
    monkeypatch.setattr(gate.signal, "SIGKILL", getattr(gate.signal, "SIGKILL", 9), raising=False)
    assert gate.shutdown(p)=={"exit":0,"signal":"SIGINT","process_group_gone":True}
    assert events==[gate.signal.SIGINT]



def test_network_policy_does_not_depend_on_a_remote_address(monkeypatch):
    rules = {}
    class Call:
        def __init__(self, func):
            self.func = func
        def __call__(self, *values):
            return self.func(*values)
    lib=type("Lib",(),{})()
    names=[]
    def syscall(name):
        names.append(name.decode())
        return len(names)-1
    def rule(_, action, code, count, cmp):
        assert action & 0xFFFF == gate.errno.EPERM
        if count:
            c=cmp.contents
            rules[names[code]]=(c.arg,c.op,c.datum_a)
        else:
            rules[names[code]]=None
        return 0
    for name, func in {
        "seccomp_init":lambda *_:1,
        "seccomp_release":lambda *_:None,
        "seccomp_load":lambda *_:0,
        "seccomp_syscall_resolve_name":syscall,
        "seccomp_rule_add_array":rule,
    }.items():
        setattr(lib,name,Call(func))
    monkeypatch.setattr(gate.ctypes,"CDLL",lambda *a,**kw:lib)
    gate.restrict_child_network()
    assert rules["connect"] is None
    assert rules["sendto"] == (4,1,0)  # accept server replies only with NULL destination pointer
    assert rules["sendmsg"] is None and rules["sendmmsg"] is None
    assert rules["socket"] == (0,1,gate.socket.AF_INET)


def test_exact_pinned_053_studio_version_is_explicitly_supported():
    assert gate.VERSIONS == ("0.7.4", "0.8.51", "0.8.53")
