"""Opt-in shell heuristic, not a proof of filesystem/environment equivalence."""

import shlex


def is_read_only(command):
    command = command.strip()
    # Reject shell composition, expansion, redirection and multiline scripts,
    # even when the punctuation is quoted. Never execute commands to classify.
    if not command or any(c in command for c in "\n\r;|&<>$`(){}\\"):
        return False
    try:
        words = shlex.split(command, comments=False, posix=True)
    except ValueError:
        return False
    if not words:
        return False
    executable = words[0]
    if executable not in (
        "ls",
        "pwd",
        "cat",
        "/bin/ls",
        "/bin/pwd",
        "/bin/cat",
        "/usr/bin/ls",
        "/usr/bin/pwd",
        "/usr/bin/cat",
    ):
        return False
    name = executable.rsplit("/", 1)[-1]
    args = words[1:]
    if name == "pwd":
        return all(a in ("-L", "-P", "--") for a in args)
    if name == "ls":
        return True
    # cat with no file or '-' reads stdin, so exclude it. Only standard display
    # flags are admitted; unknown options stay stateful.
    files = []
    options = True
    for arg in args:
        if arg == "--" and options:
            options = False
            continue
        if arg == "-":
            return False
        if options and arg.startswith("-"):
            if len(arg) < 2 or any(c not in "AbEenstTuv" for c in arg[1:]):
                return False
        else:
            files.append(arg)
    return bool(files)
