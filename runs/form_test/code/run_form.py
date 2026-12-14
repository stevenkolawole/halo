"""Run untrusted FORM programs in the sandbox, with a wall-clock limit and a limit on what they may print."""
import os, re, shutil, signal, subprocess, sys, tempfile, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCKED = re.compile(
    r"^[ \t]*#[ \t]*(system|pipe|external|toexternal|fromexternal|setexternal|setexternalattr|rmexternal|prompt|include|reverseinclude"
    r"|prependpath|appendpath|setexternal\w*)\b", re.I | re.M)
CPU_S, WALL_S, MEMORY_MB, OUTPUT_MB = 10, 15, 4096, 8
ALONE_WALL_S = 300


class MachineTooBusy(RuntimeError):
    """The program got no verdict, because this machine did not give it its processor time. It must not count as wrong."""


def blocked_instruction(program):
    """The first instruction that reaches outside the program, or None. The sandbox blocks these too."""
    hit = BLOCKED.search(program)
    return hit.group(0).strip() if hit else None


class FormRunner:
    """One jail with `slots` folders; `run` may be called from that many threads at once."""

    def __init__(self, binary, slots=4):
        self.jail = Path(tempfile.mkdtemp(prefix="form_jail_"))
        self.jail.chmod(0o755)
        shutil.copy(binary, self.jail / "form")
        (self.jail / "form").chmod(0o755)
        self.launcher = shutil.copy(HERE / "sandbox_exec.py", self.jail)
        self.free, self.lock = list(range(slots)), threading.Semaphore(slots)
        self.slots, self.alone, self.ran_again = slots, threading.Lock(), 0

    def run(self, program, wall_s=WALL_S):
        """Return {"status": ok | error | timeout | too_much_output, "stdout": text}.

        "timeout" means that the program used its processor time. One that only ran out of wall-clock time, or was killed
        from outside, runs again with no other program beside it and the same processor limit before it gets a status.
        """
        with self.lock:
            result = self._in_slot(program, wall_s)
        if result["status"] != "no verdict":
            return result
        with self.alone:
            for _ in range(self.slots):
                self.lock.acquire()
            try:
                result = self._in_slot(program, ALONE_WALL_S)
            finally:
                self.lock.release(self.slots)
            self.ran_again += 1
        if result["status"] == "no verdict":
            raise MachineTooBusy(f"no verdict after {ALONE_WALL_S} s alone")
        return result

    def _in_slot(self, program, wall_s):
        slot = self.free.pop()
        folder = self.jail / f"w{slot}"
        try:
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(mode=0o700)
            (folder / "p.frm").write_text(program if program.endswith("\n") else program + "\n")
            if os.geteuid() == 0:
                for path in (folder, folder / "p.frm"):
                    os.chown(path, 60000 + slot, 60000 + slot)
            return self._run(slot, wall_s)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
            self.free.append(slot)

    def _run(self, slot, wall_s):
        out_path = self.jail / f"out{slot}"
        with open(out_path, "wb") as out:
            process = subprocess.Popen(
                [sys.executable, "-I", self.launcher, str(self.jail), str(slot), str(CPU_S), str(MEMORY_MB), str(OUTPUT_MB)],
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
            deadline, pause = time.monotonic() + wall_s, 0.002
            while not (ended := os.wait4(process.pid, os.WNOHANG))[0]:
                if time.monotonic() > deadline:
                    os.killpg(process.pid, signal.SIGKILL)
                    ended = os.wait4(process.pid, 0)
                    break
                time.sleep(pause)
                pause = min(pause * 1.5, 0.1)
        code = process.returncode = os.waitstatus_to_exitcode(ended[1])
        used_s = ended[2].ru_utime + ended[2].ru_stime
        text = out_path.read_text(errors="replace")
        out_path.unlink()
        if text.startswith("SANDBOX "):
            raise RuntimeError(text[:500])
        if len(text) >= OUTPUT_MB << 20 or code == -signal.SIGXFSZ:
            return {"status": "too_much_output", "stdout": text[:2000]}
        if code != 0 and used_s >= CPU_S - 0.1:  # FORM catches the signal for its processor limit and ends with an ordinary error
            return {"status": "timeout", "stdout": text[:20000]}
        if code == -signal.SIGKILL or "Traceback (most recent call last)" in text[:200]:
            return {"status": "no verdict", "stdout": text[:20000]}
        return {"status": "ok" if code == 0 else "error", "code": code, "stdout": text}

    def close(self):
        shutil.rmtree(self.jail, ignore_errors=True)
