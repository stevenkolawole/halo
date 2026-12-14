"""Run one FORM program with no network, no child processes and no files outside its own folder, then replace this process by FORM.

Usage: python3 -I sandbox_exec.py <jail> <slot> <cpu seconds> <memory MB> <output MB>
The jail holds the binary `form` and one folder per slot (`w<slot>`) with `p.frm`.
As root: chroot into the jail and switch to a user id of its own. Otherwise: Landlock.
"""
import ctypes, os, resource, struct, sys

libc = ctypes.CDLL(None, use_errno=True)
NR_LANDLOCK_CREATE, NR_LANDLOCK_ADD, NR_LANDLOCK_RESTRICT = 444, 445, 446
DENIED = dict(
    clone=56, fork=57, vfork=58, clone3=435, socket=41, socketpair=53, connect=42, ptrace=101, kill=62, tkill=200,
    mount=165, umount2=166, chroot=161, unshare=272, setns=308, bpf=321, io_uring_setup=425, process_vm_readv=310,
    process_vm_writev=311, pidfd_open=434, pidfd_getfd=438, open_by_handle_at=304, keyctl=250, add_key=248,
    execveat=322, userfaultfd=323, perf_event_open=298, shmget=29, msgget=68, semget=64, memfd_create=319)


def check(result, what):
    if result < 0:
        sys.exit(f"SANDBOX {what}: {os.strerror(ctypes.get_errno())}")
    return result


def deny_system_calls():
    def op(code, jt, jf, k):
        return struct.pack("HBBI", code, jt, jf, k)
    numbers = sorted(DENIED.values())
    n = len(numbers)
    program = [op(0x20, 0, 0, 4), op(0x15, 1, 0, 0xC000003E), op(0x06, 0, 0, 0x80000000),
               op(0x20, 0, 0, 0), op(0x35, n, 0, 0x40000000)]
    program += [op(0x15, n - i, 0, number) for i, number in enumerate(numbers)]
    program += [op(0x06, 0, 0, 0x7FFF0000), op(0x06, 0, 0, 0x00050001)]
    program[4] = op(0x35, n + 1, 0, 0x40000000)
    code = ctypes.create_string_buffer(b"".join(program))
    head = ctypes.create_string_buffer(struct.pack("HxxxxxxP", len(program), ctypes.addressof(code)))
    check(libc.prctl(22, 2, head, 0, 0), "seccomp")


def landlock_only(binary, folder):
    abi = libc.syscall(NR_LANDLOCK_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint(1))
    if abi < 1:
        sys.exit("SANDBOX not root and Landlock is not available")
    every = (1 << 13) - 1 | (1 << 13 if abi >= 2 else 0) | (1 << 14 if abi >= 3 else 0)
    attr = ctypes.create_string_buffer(struct.pack("Q", every))
    rules = check(libc.syscall(NR_LANDLOCK_CREATE, attr, ctypes.c_size_t(8), ctypes.c_uint(0)), "landlock create")
    read, execute = 1 << 2, 1
    for path, access in ((binary, read | execute), (folder, every & ~execute)):
        fd = os.open(path, os.O_PATH)
        rule = ctypes.create_string_buffer(struct.pack("=Qi", access, fd))
        check(libc.syscall(NR_LANDLOCK_ADD, rules, 1, rule, ctypes.c_uint(0)), "landlock rule")
        os.close(fd)
    check(libc.syscall(NR_LANDLOCK_RESTRICT, rules, ctypes.c_uint(0)), "landlock restrict")


def main():
    jail, slot, cpu, memory, output = sys.argv[1], *map(int, sys.argv[2:])
    folder = f"/w{slot}"
    root = os.geteuid() == 0
    if root:
        os.chroot(jail)
        binary = "/form"
    else:
        binary, folder = f"{jail}/form", jail + folder
    os.chdir(folder)
    for what, value in ((resource.RLIMIT_CPU, cpu), (resource.RLIMIT_AS, memory << 20), (resource.RLIMIT_FSIZE, output << 20),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64)):
        hard = value + 2 if what == resource.RLIMIT_CPU else value  # so that the processor limit does not look like a kill from outside
        resource.setrlimit(what, (value, hard))
    if root:
        os.setgroups([])
        os.setresgid(60000 + slot, 60000 + slot, 60000 + slot)
        os.setresuid(60000 + slot, 60000 + slot, 60000 + slot)
    check(libc.prctl(38, 1, 0, 0, 0), "no_new_privs")
    if not root:
        landlock_only(binary, folder)
    os.closerange(3, 256)
    deny_system_calls()
    os.execve(binary, ["form", "-q", "-t", folder, "p.frm"], {})


main()
