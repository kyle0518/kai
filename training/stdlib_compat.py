"""Small standard-library shims for CPython 3.10 training tools."""
import hashlib


def file_digest(stream, algorithm):
    """Hash a binary stream to EOF without loading the whole file in RAM."""
    if hasattr(hashlib, 'file_digest'):
        return hashlib.file_digest(stream, algorithm)
    digest = hashlib.new(algorithm)
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest
