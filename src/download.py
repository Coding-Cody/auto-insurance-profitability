import hashlib, zipfile, pathlib, subprocess

root = pathlib.Path("data/raw")
root.mkdir(parents=True, exist_ok=True)
z = root / "motor.zip"
if not z.exists():
    subprocess.run(
        [
            "curl",
            "-fLsS",
            "https://data.mendeley.com/public-api/zip/sw4jmdb2sm/download/1",
            "-o",
            str(z),
        ],
        check=True,
    )
with zipfile.ZipFile(z) as archive:
    for name in archive.namelist():
        if name.endswith((".csv", ".xlsx")):
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() not in (
                "6a47d19d5278a049ea0aeaf39c955cc26068639bdc58cb4523b201e740f0faf4",
                "cde44e797a7fd34de29199c78c9301d6f00ed94fd725b4fe8e67e6c2c4cc2e41",
            ):
                raise ValueError("Source hash mismatch")
            (root / ("motor" + pathlib.Path(name).suffix)).write_bytes(data)
