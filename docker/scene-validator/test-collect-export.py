#!/usr/bin/env python3
"""Cases for collect-export.py against hostile tar streams (menger#78). Prints one line per case,
`ok   - <what>` or `FAIL - <what>`, as test-containment.sh does; exit status 1 if any failed.
Run by `test-containment.sh flags`."""
import importlib.util
import io
import os
import stat
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("collect_export",
                                              os.path.join(HERE, "collect-export.py"))
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)

FAILURES = 0
SCRATCH = tempfile.TemporaryDirectory(prefix="collect-")
LIMIT = 10_000
SECONDS = 60


def report(passed, what, detail=""):
    global FAILURES
    if not passed:
        FAILURES += 1
    print(("ok   - " if passed else "FAIL - ") + "export copy-out: " + what +
          ("" if passed else f": {detail}"))


def archive(entries, fmt=tarfile.PAX_FORMAT):
    """A tar stream of entries: (name, data) for a file, or a TarInfo-making callable."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=fmt) as tar:
        for entry in entries:
            if callable(entry):
                entry(tar)
                continue
            name, data = entry
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def directory(name, mode=0o755):
    def add(tar):
        info = tarfile.TarInfo(name)
        info.type, info.mode = tarfile.DIRTYPE, mode
        tar.addfile(info)
    return add


def file_with_mode(name, data, mode):
    def add(tar):
        info = tarfile.TarInfo(name)
        info.size, info.mode = len(data), mode
        tar.addfile(info, io.BytesIO(data))
    return add


def copy(stream, limit=LIMIT, max_entries=100, seconds=SECONDS, prepare=None):
    """(host listing, files copied, skipped, destination) of copying the stream into a new
    directory, which `prepare(destination)` may fill first."""
    destination = tempfile.mkdtemp(dir=SCRATCH.name)
    if prepare:
        prepare(destination)
    files, _, skipped = collector.collect(io.BytesIO(stream), destination, limit, max_entries,
                                          seconds)
    listing = sorted(os.path.relpath(os.path.join(root, name), destination)
                     for root, dirs, names in os.walk(destination) for name in dirs + names)
    return listing, files, skipped, destination


def said(skipped, text):
    return any(text in line for line in skipped)


def test_long_names():
    long_name = "a" * 100 + "/" + "b" * 100 + "/file.txt"
    for label, fmt in (("PAX", tarfile.PAX_FORMAT), ("GNU", tarfile.GNU_FORMAT)):
        listing, files, skipped, _ = copy(archive([(long_name, b"x")], fmt))
        report(files == 1 and not skipped and long_name in listing,
               f"a {label} long name is copied", f"{listing} {skipped}")


def test_names_in_bytes():
    ok_name, long_name = "é" * 127, "é" * 130
    listing, files, skipped, _ = copy(
        archive([(ok_name, b"x"), (long_name, b"y"), ("after", b"z")]))
    report(files == 2 and said(skipped, "longer than 255 bytes") and "after" in listing,
           "a name part is counted in bytes: 254 pass, 260 are refused", f"{listing} {skipped}")
    listing, files, skipped, _ = copy(archive([("x" * 256, b"x"), ("after", b"z")]))
    report(files == 1 and said(skipped, "longer than 255 bytes"),
           "a name part of 256 bytes is refused", f"{listing} {skipped}")


def test_control_characters():
    listing, files, skipped, _ = copy(archive([("bad\nname", b"x"), ("tab\tname", b"x"),
                                                ("fine", b"z")]))
    report(files == 1 and listing == ["fine"] and said(skipped, "control character"),
           "a newline or another control character in a name is refused", f"{listing} {skipped}")


def test_depth():
    deep = "/".join(["d"] * (collector.MAX_DEPTH - 1))
    too_deep = "/".join(["d"] * collector.MAX_DEPTH)
    listing, files, skipped, _ = copy(archive([(deep + "/ok", b"x"), (too_deep + "/no", b"x")]))
    report(files == 1 and said(skipped, "deep"), f"a path of {collector.MAX_DEPTH + 1} parts is "
           f"refused, one of {collector.MAX_DEPTH} is not", f"{files} {skipped}")


def test_malformed_headers():
    good = archive([("first", b"1")])[:1024]   # one entry, no end of archive yet
    garbage = b"this is not a tar header, it is 100 bytes of text" * 12
    listing, files, skipped, _ = copy(good + garbage + archive([("later", b"2")]))
    report(files == 1 and "later" not in listing and said(skipped, "a header cannot be read"),
           "a header that cannot be read stops the copy and says so; earlier files stay",
           f"{listing} {skipped}")
    pax = b"0 path=x\n"   # a pax record of length 0
    info = tarfile.TarInfo("././@PaxHeader")
    info.type, info.size = tarfile.XHDTYPE, len(pax)
    bad = info.tobuf(tarfile.GNU_FORMAT) + pax + b"\0" * (512 - len(pax))
    listing, files, skipped, _ = copy(good + bad + archive([("later", b"2")]))
    report(files == 1 and "later" not in listing and said(skipped, "header cannot be read"),
           "a malformed pax header is named, nothing after it is taken", f"{listing} {skipped}")


def with_size_field(name, field):
    """A tar header for an empty file whose size field is the given 12 bytes."""
    header = bytearray(tarfile.TarInfo(name).tobuf(tarfile.GNU_FORMAT)[:512])
    header[124:136] = field
    header[148:156] = b" " * 8
    header[148:155] = b"%06o\0" % sum(header)
    return bytes(header)


def test_bogus_size():
    """tarfile itself does not read a header with a negative size: it is the end of the usable
    stream, named; copy_entry's own check is the second line of defence."""
    info = tarfile.TarInfo("negative")
    info.pax_headers = {"size": "-5"}
    for label, header in (("base-256", with_size_field("negative", b"\xff" * 12)),
                          ("pax", info.tobuf(tarfile.PAX_FORMAT))):
        stream = archive([("first", b"1")])[:1024] + header + archive([("later", b"2")])
        listing, files, skipped, _ = copy(stream)
        report(files == 1 and "later" not in listing and said(skipped, "header cannot be read"),
               f"a negative size ({label}) is named and stops the copy", f"{listing} {skipped}")


def test_file_and_directory_of_one_name():
    stream = archive([("x", b"file"), directory("x/"), ("x/inner", b"i"), directory("y/"),
                      ("y", b"file"), ("z/inner", b"i"), ("z", b"file")])
    listing, files, skipped, destination = copy(stream)
    with open(os.path.join(destination, "x"), "rb") as kept:
        content = kept.read()
    report(content == b"file" and "x/inner" not in listing and len(skipped) == 4 and
           said(skipped, "'x/inner'") and said(skipped, "'y'") and said(skipped, "'z'") and
           os.path.isdir(os.path.join(destination, "y")),
           "a file and a directory of one name: the first one stays, the other is refused",
           f"{listing} {skipped}")


def test_modes():
    stream = archive([file_with_mode("setuid", b"x", 0o4755),
                      file_with_mode("setgid", b"x", 0o2755), directory("d/", 0o2777),
                      file_with_mode("d/sticky", b"x", 0o1777)])
    listing, files, skipped, destination = copy(stream)
    modes = {name: stat.S_IMODE(os.lstat(os.path.join(destination, name)).st_mode)
             for name in ("setuid", "setgid", "d", "d/sticky")}
    report(modes == {"setuid": 0o644, "setgid": 0o644, "d": 0o755, "d/sticky": 0o644} and
           not skipped, "setuid, setgid and sticky bits are cleared; modes are 644 and 755",
           f"{ {k: oct(v) for k, v in modes.items()} }")


def test_entry_limit():
    stream = archive([(f"f{i}", b"x") for i in range(5)])
    listing, files, skipped, _ = copy(stream, max_entries=3)
    report(files == 3 and sum("limit of entries" in line for line in skipped) == 2,
           "entries past the limit are refused, one line each", f"{listing} {skipped}")


def test_stream_budget():
    chunk = b"x" * 600_000
    stream = archive([("small", b"s")] + [(f"big{i}", chunk) for i in range(4)])
    listing, files, skipped, _ = copy(stream, limit=1000, max_entries=2)
    report("small" in listing and said(skipped, "the copy stopped"),
           "a stream longer than the limits allow is cut off and says so", f"{listing} {skipped}")


def test_clock():
    listing, files, skipped, _ = copy(archive([("a", b"1"), ("b", b"2")]), seconds=-1)
    report(files == 0 and said(skipped, "stopped after"),
           "a copy past its time limit stops", f"{listing} {skipped}")


def link(name, target, kind):
    def add(tar):
        info = tarfile.TarInfo(name)
        info.type, info.linkname = kind, target
        tar.addfile(info)
    return add


def test_names_that_leave_the_directory():
    """The Zip Slip cases (SonarCloud S6096 on menger PR #215): nothing lands outside."""
    outside = tempfile.mkdtemp(dir=SCRATCH.name)
    escapes = ["../escape-up", "a/../../escape-nested", os.path.join(outside, "escape-absolute")]
    stream = archive([(name, b"x") for name in escapes] + [("fine", b"z")])
    listing, files, skipped, destination = copy(stream)
    parent = os.path.dirname(destination)
    leaked = [name for name in ("escape-up", "escape-nested") if os.path.exists(
        os.path.join(parent, name))] + os.listdir(outside)
    report(files == 1 and listing == ["fine"] and not leaked and len(skipped) == 3 and
           said(skipped, "leaves the directory") and said(skipped, "absolute"),
           "a name with `..` or an absolute name is refused and nothing is written outside",
           f"{listing} {skipped} leaked={leaked}")


def test_links_in_the_archive():
    outside = tempfile.mkdtemp(dir=SCRATCH.name)
    stream = archive([link("sym", outside, tarfile.SYMTYPE), ("sym/through", b"x"),
                      link("hard", "/etc/passwd", tarfile.LNKTYPE), ("fine", b"z")])
    listing, files, skipped, destination = copy(stream)
    # "sym/through" makes a real directory "sym" once the link of that name was refused
    links = [name for name in listing if os.path.islink(os.path.join(destination, name))]
    report(files == 2 and "fine" in listing and not links and not os.listdir(outside) and
           said(skipped, "'sym'") and said(skipped, "'hard'"),
           "symbolic and hard links are refused, and nothing is written through one",
           f"{listing} {skipped}")


def test_a_link_on_the_host_is_not_followed():
    outside = tempfile.mkdtemp(dir=SCRATCH.name)

    def prepare(destination):
        os.symlink(outside, os.path.join(destination, "linked"))
    listing, files, skipped, _ = copy(archive([("linked/file", b"x"), ("fine", b"z")]),
                                      prepare=prepare)
    report(files == 1 and not os.listdir(outside) and said(skipped, "is a link"),
           "a directory on the host that is a link is not written through",
           f"{listing} {skipped} outside={os.listdir(outside)}")


def test_temporary_names_are_ours():
    def prepare(destination):
        with open(os.path.join(destination, ".partial-deadbeef"), "w") as mine:
            mine.write("mine")
    original = collector.secrets.token_hex
    collector.secrets.token_hex = lambda n: "deadbeef"
    try:
        listing, files, skipped, destination = copy(archive([("a", b"1")]), prepare=prepare)
    finally:
        collector.secrets.token_hex = original
    with open(os.path.join(destination, ".partial-deadbeef")) as mine:
        content = mine.read()
    report(content == "mine" and files == 0 and said(skipped, "no unused temporary name"),
           "a temporary name that is taken is never overwritten or removed", f"{content} {skipped}")
    listing, files, skipped, destination = copy(archive([("a", b"1")]), prepare=prepare)
    report(files == 1 and os.path.exists(os.path.join(destination, ".partial-deadbeef")),
           "files of others that look like temporary names are left alone", f"{listing}")


def main():
    for test in [value for name, value in sorted(globals().items()) if name.startswith("test_")]:
        test()
    SCRATCH.cleanup()
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
