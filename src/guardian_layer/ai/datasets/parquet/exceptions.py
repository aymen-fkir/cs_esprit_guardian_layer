"""Errors of the Parquet copies (#158)."""


class ParquetManifestMissing(FileNotFoundError):
    """The folder holds no manifest.json: it is not a Parquet copy."""


class ParquetSourceMissing(LookupError):
    """The copy's manifest lists no such source: it was not exported."""


class ParquetSettingsMismatch(ValueError):
    """The current settings ask for readings the copy does not hold as asked."""


class ParquetCopyIncomplete(ValueError):
    """A source's Parquet parts hold fewer or more rows than its manifest lists."""
