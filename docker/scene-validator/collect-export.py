#!/usr/bin/env python3
"""Copies what the render window's container left in its export directory to the host's
(menger#78). Reads the tar stream `tar -c` wrote inside the container from stdin, and extracts
from it by itself, entry by entry: the container wrote it, so nothing in it is trusted, and the
host's `tar` is never run on it.

  usage: tar -c ... | collect-export.py <host export dir> <limit bytes> <max entries>

Copied: regular files and directories, below the host directory, under names without `..`, an
absolute path or an empty part. Not copied, with a line on stderr saying why: symbolic and hard
links, devices, FIFOs, anything else, and everything past the limits (the files' bytes in all, the
number of entries). Files get mode 0644 and directories 0755 whatever the archive says. A file
is written under a temporary name inside its directory and renamed when complete, so a name on
the host is never half a file; a launcher killed halfway leaves `.partial*` names in the export
directory and nowhere else. Nothing is written through a link on the host: every directory is
opened with O_NOFOLLOW, relative to its parent's descriptor.

Exit status 1 when anything was not copied, else 0.
"""
import os
import sys
import tarfile

CHUNK = 1 << 20
MAX_REPORTED = 20
STREAM_OVERHEAD_PER_ENTRY = 2048   # tar headers and padding, with room for long names
STREAM_OVERHEAD_FIXED = 1 << 20
MAX_NAME_LENGTH = 255


class Skip(Exception):
    """An entry that is not copied; the message says why."""


class Limited:
    """A read-only stream that ends after `remaining` bytes, whatever the source goes on to give."""

    def __init__(self, source, remaining):
        self.source, self.remaining = source, remaining

    def read(self, size=-1):
        size = self.remaining if size is None or size < 0 else min(size, self.remaining)
        data = self.source.read(size)
        self.remaining -= len(data)
        return data


def name_parts(name):
    """The components of an archive name, or Skip: relative, no `..`, no NUL, short parts."""
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if name.startswith("/") or ".." in parts or "\0" in name:
        raise Skip("name is absolute or leaves the directory")
    if any(len(part) > MAX_NAME_LENGTH for part in parts):
        raise Skip("name part too long")
    return parts


def open_directory(root, parts):
    """A descriptor of root/<parts>, made as needed; never through a link."""
    current = root
    try:
        for part in parts:
            try:
                os.mkdir(part, 0o755, dir_fd=current)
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


def write_file(root, parts, member, archive):
    parent = open_directory(root, parts[:-1])
    temporary = f".partial{os.getpid()}"
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644,
                     dir_fd=parent)
        with os.fdopen(fd, "wb") as out:
            source, left = archive.extractfile(member), member.size
            while left:
                data = source.read(min(CHUNK, left))
                if not data:
                    raise Skip("the archive ends inside the file")
                out.write(data)
                left -= len(data)
        try:
            os.rename(temporary, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
        except IsADirectoryError:
            raise Skip("a directory of that name exists on the host")
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=parent)
        except OSError:
            pass
        raise
    finally:
        if parent != root:
            os.close(parent)


def collect(stream, destination, limit, max_entries):
    """Extracts the stream into destination; (files copied, bytes copied, reasons skipped)."""
    skipped, files, copied, entries = [], 0, 0, 0
    root = os.open(destination, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    budget = limit + max_entries * STREAM_OVERHEAD_PER_ENTRY + STREAM_OVERHEAD_FIXED
    try:
        archive = tarfile.open(fileobj=Limited(stream, budget), mode="r|", encoding="utf-8",
                               errors="surrogateescape")
        for member in archive:
            entries += 1
            try:
                if entries > max_entries:
                    raise Skip("more than the limit of entries")
                parts = name_parts(member.name)
                if member.isdir():
                    made = open_directory(root, parts)
                    if made != root:
                        os.close(made)
                    continue
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
                    raise Skip("not a regular file or directory (type %r)" % member.type)
                if not parts:
                    raise Skip("no name")
                if copied + member.size > limit:
                    raise Skip("would take the copy past the limit")
                write_file(root, parts, member, archive)
                files, copied = files + 1, copied + member.size
            except Skip as why:
                skipped.append(f"{member.name!r}: {why}")
    except (tarfile.TarError, EOFError, OSError) as error:
        skipped.append(f"the archive is unreadable or cut short ({error})")
    finally:
        os.close(root)
    return files, copied, skipped


def main(argv):
    destination, limit, max_entries = argv[1], int(argv[2]), int(argv[3])
    files, copied, skipped = collect(sys.stdin.buffer, destination, limit, max_entries)
    print(f"render window: {files} file(s), {copied} bytes copied to {destination}",
          file=sys.stderr)
    for line in skipped[:MAX_REPORTED]:
        print(f"render window: not copied: {line}", file=sys.stderr)
    if len(skipped) > MAX_REPORTED:
        print(f"render window: ... and {len(skipped) - MAX_REPORTED} more", file=sys.stderr)
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
