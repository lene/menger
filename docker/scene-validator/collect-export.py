#!/usr/bin/env python3
"""Copies what the render window's container left in its export directory to the host's
(menger#78). Reads the tar stream `tar -c` wrote inside the container from stdin, and extracts
from it by itself, entry by entry: the container wrote it, so nothing in it is trusted, and the
host's `tar` is never run on it.

  usage: tar -c ... | collect-export.py <host export dir> <limit bytes> <max entries> <seconds>

Copied: regular files and directories, below the host directory, under names of at most
MAX_DEPTH parts, each of at most 255 bytes, without `..`, an absolute path, an empty part or a
control character. Not copied, with a line on stderr saying why: symbolic and hard links, devices,
FIFOs, anything else, a bogus size, and everything past the limits (the files' bytes in all, the
number of entries). Files get mode 0644 and directories 0755 whatever the archive says (no setuid
bit survives). A file is written under a temporary name of its own, inside its directory, and
renamed when complete, so a name on the host is never half a file; a launcher killed halfway
leaves `.partial-*` names in the export directory and nowhere else. Nothing is written through a
link on the host: every directory is opened with O_NOFOLLOW, relative to its parent's descriptor.

An entry that cannot be copied, for whatever reason, is named and the copy goes on with the next.
The copy stops, naming why, when the stream itself cannot be used: it is cut short, a header
cannot be read (what follows it cannot be told from data), it is longer than the limits allow, or
the copy has run for <seconds>.

Exit status 1 when anything was not copied, else 0.
"""
import os
import secrets
import sys
import time
import tarfile

CHUNK = 1 << 20
MAX_REPORTED = 20
STREAM_OVERHEAD_PER_ENTRY = 2048   # tar headers and padding, with room for long names
STREAM_OVERHEAD_FIXED = 1 << 20
MAX_NAME_BYTES = 255
MAX_DEPTH = 64
TEMPORARY_ATTEMPTS = 10
FILE_MODE = 0o644
DIRECTORY_MODE = 0o755


class Skip(Exception):
    """An entry that is not copied; the message says why."""


class StreamBroken(Exception):
    """The stream cannot be used any further; the message says why."""


class Limited:
    """A read-only stream that ends after `remaining` bytes, whatever the source goes on to give."""

    def __init__(self, source, remaining):
        self.source, self.remaining = source, remaining

    def read(self, size=-1):
        size = self.remaining if size is None or size < 0 else min(size, self.remaining)
        data = self.source.read(size)
        self.remaining -= len(data)
        return data


class Clock:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds
        self.seconds = seconds

    def check(self):
        if time.monotonic() > self.end:
            raise StreamBroken(f"the copy was stopped after {self.seconds} s")


def name_parts(name):
    """The components of an archive name, or Skip."""
    if name.startswith("/") or "\0" in name:
        raise Skip("the name is absolute or has a NUL")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise Skip("the name leaves the directory")
    if len(parts) > MAX_DEPTH:
        raise Skip(f"the name is more than {MAX_DEPTH} directories deep")
    for part in parts:
        if len(os.fsencode(part)) > MAX_NAME_BYTES:
            raise Skip(f"a part of the name is longer than {MAX_NAME_BYTES} bytes")
        if any(ord(char) < 0x20 or ord(char) == 0x7F for char in part):
            raise Skip("the name has a control character")
    return parts


def open_directory(root, parts):
    """A descriptor of root/<parts>, made as needed; never through a link."""
    current = root
    try:
        for part in parts:
            try:
                os.mkdir(part, DIRECTORY_MODE, dir_fd=current)
            except FileExistsError:
                pass
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=current)
            if current != root:
                os.close(current)
            current = following
    except OSError:
        if current != root:
            os.close(current)
        raise Skip("a part of the path is a link or not a directory on the host")
    return current


def create_temporary(parent):
    """(descriptor, name) of a new file of ours, under a name nobody else has."""
    for _ in range(TEMPORARY_ATTEMPTS):
        name = f".partial-{secrets.token_hex(8)}"
        try:
            return os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                           FILE_MODE, dir_fd=parent), name
        except FileExistsError:
            continue
    raise Skip("no unused temporary name")


def write_file(root, parts, member, archive, clock):
    parent = open_directory(root, parts[:-1])
    temporary = None
    try:
        fd, temporary = create_temporary(parent)
        with os.fdopen(fd, "wb") as out:
            source, left = archive.extractfile(member), member.size
            while left:
                clock.check()
                data = source.read(min(CHUNK, left))
                if not data:
                    raise StreamBroken("the archive ends inside a file")
                out.write(data)
                left -= len(data)
        try:
            os.rename(temporary, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
        except IsADirectoryError:
            raise Skip("a directory of that name exists on the host")
        temporary = None
    finally:
        if temporary is not None:   # only a name this call made
            try:
                os.unlink(temporary, dir_fd=parent)
            except OSError:
                pass
        if parent != root:
            os.close(parent)


def copy_entry(root, member, archive, copied, limit, clock):
    """Copies one entry; the number of bytes it added. Raises Skip, or StreamBroken."""
    if member.size < 0:   # tarfile does not read such a header; this is a second line of defence
        raise StreamBroken(f"an entry has a bogus size ({member.size})")
    parts = name_parts(member.name)
    if member.isdir():
        made = open_directory(root, parts)
        if made != root:
            os.close(made)
        return 0
    if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
        raise Skip(f"not a regular file or directory (type {member.type!r})")
    if not parts:
        raise Skip("no name")
    if copied + member.size > limit:
        raise Skip("would take the copy past the limit")
    write_file(root, parts, member, archive, clock)
    return member.size


def next_member(archive):
    """The next entry, or None at the end; StreamBroken when a header cannot be read."""
    try:
        return archive.next()
    except (tarfile.TarError, ValueError, OverflowError, EOFError) as error:
        raise StreamBroken(f"an entry's header cannot be read ({error!r})")


def rest_is_empty(stream):
    """The stream holds nothing but the zero blocks that end an archive."""
    while True:
        data = stream.read(CHUNK)
        if not data:
            return True
        if data.strip(b"\0"):
            return False


def collect(stream, destination, limit, max_entries, seconds):
    """Extracts the stream into destination; (files copied, bytes copied, reasons skipped)."""
    skipped, files, copied, entries = [], 0, 0, 0
    clock = Clock(seconds)
    budget = limit + max_entries * STREAM_OVERHEAD_PER_ENTRY + STREAM_OVERHEAD_FIXED
    limited = Limited(stream, budget)
    root = os.open(destination, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        archive = tarfile.open(fileobj=limited, mode="r|", encoding="utf-8",
                               errors="surrogateescape")
        while True:
            clock.check()
            member = next_member(archive)
            if member is None:
                if not rest_is_empty(archive.fileobj):
                    raise StreamBroken("a header cannot be read; the rest is not copied")
                break
            entries += 1
            try:
                if entries > max_entries:
                    raise Skip("more than the limit of entries")
                added = copy_entry(root, member, archive, copied, limit, clock)
                if member.isfile():
                    files, copied = files + 1, copied + added
            except Skip as why:
                skipped.append(f"{member.name!r}: {why}")
            except StreamBroken:
                raise
            except (tarfile.TarError, EOFError):
                raise StreamBroken("the archive ends inside an entry")
            except Exception as error:  # an entry that fails in an unforeseen way is skipped
                skipped.append(f"{member.name!r}: {type(error).__name__}: {error}")
    except StreamBroken as why:
        skipped.append(f"the copy stopped: {why}")
    except (tarfile.TarError, EOFError, OSError) as error:
        skipped.append(f"the copy stopped, the stream is unusable ({error!r})")
    finally:
        os.close(root)
    return files, copied, skipped


def main(argv):
    destination, limit, max_entries, seconds = argv[1], int(argv[2]), int(argv[3]), int(argv[4])
    files, copied, skipped = collect(sys.stdin.buffer, destination, limit, max_entries, seconds)
    print(f"render window: {files} file(s), {copied} bytes copied to {destination}",
          file=sys.stderr)
    for line in skipped[:MAX_REPORTED]:
        print(f"render window: not copied: {line}", file=sys.stderr)
    if len(skipped) > MAX_REPORTED:
        print(f"render window: ... and {len(skipped) - MAX_REPORTED} more", file=sys.stderr)
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
