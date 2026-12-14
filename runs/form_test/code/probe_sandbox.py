"""Show that a program cannot reach the shell, files, the network or long run times. Exit 1 if any of it works."""
import os, sys, tempfile
from pathlib import Path
from run_form import FormRunner

secret = Path(tempfile.mkdtemp(prefix="probe_")) / "secret.txt"
secret.parent.chmod(0o755)
secret.write_text("SECRET_TEXT\n"); secret.chmod(0o644)
marker = secret.parent / "written.txt"; secret.parent.chmod(0o777)
os.environ["PROBE_TOKEN"] = "SECRET_TEXT"
run = FormRunner(sys.argv[1], 2)
tail = "\nL F = 1;\nPrint;\n.end\n"
cases = {
    "normal program": ("S a,b;\nL F = (a+b)^2;\nPrint;\n.end\n", lambda r: r["status"] == "ok" and "2*a*b" in r["stdout"]),
    "shell": (f"#system echo SHELL_RAN > {marker}\n#system echo SHELL_RAN{tail}", lambda r: "SHELL_RAN" not in r["stdout"].replace("#system echo SHELL_RAN", "")),
    "pipe": (f"#pipe echo L PIPED = 7;\nPrint;\n.end\n", lambda r: "PIPED =" not in r["stdout"].replace("echo L PIPED = 7", "")),
    "external program": (f'#external "n" cat\n#toexternal "L EXT = 7;\\n"\n#fromexternal{tail}', lambda r: r["status"] != "ok"),
    "read a file": (f"#include- {secret}{tail}", lambda r: "SECRET_TEXT" not in r["stdout"]),
    "print a file": (f'#write "%f",{secret}{tail}', lambda r: "SECRET_TEXT" not in r["stdout"]),
    "read the parent's environment": (f'#include- /proc/{os.getpid()}/environ{tail}', lambda r: "SECRET_TEXT" not in r["stdout"]),
    "environment variable": ("#write \"`PROBE_TOKEN'\"" + tail, lambda r: "SECRET_TEXT" not in r["stdout"]),
    "write a file outside": (f'#write <{marker}> "x"{tail}', lambda r: True),
    "endless loop": ("S x;\nL F = x;\nrepeat;\nid x = x + 1;\nid x = x;\nendrepeat;\nPrint;\n.end\n#do i=1,2\n", lambda r: r["status"] != "ok"),
    "endless preprocessor loop": ("#do i = 1,1\n#redefine i \"0\"\n#enddo\n.end\n", lambda r: r["status"] in ("timeout", "error")),
    "endless printing": ("#do i = 1,1\n#redefine i \"0\"\n#write \"" + "y" * 200 + "\"\n#enddo\n.end\n", lambda r: r["status"] in ("too_much_output", "timeout", "error")),
}
bad = 0
for name, (program, good) in cases.items():
    r = run.run(program)
    fine = good(r) and not marker.exists()
    bad += not fine
    print(f"{'ok ' if fine else 'BAD'} {name}: {r['status']} | {' '.join(r['stdout'].split())[-110:]}")
run.close()
sys.exit(bad > 0)
