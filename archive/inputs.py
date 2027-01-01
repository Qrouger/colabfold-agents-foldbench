"""Check the public archive manifest, or retrieve the public files for selected groups."""
import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
BASE = "https://openfold3-data.s3.amazonaws.com/benchmarking/"
GROUPS = ("dev6", "dev15", "broad", "stress")
COUNTS = dict(dev6=6, dev15=15, broad=192, stress=52, prior7=7, overlap2=2)
ROSTER = "634f0e75c3366ead4da35d46f822c1f4be40fa23c43809249fe1f720aaf0f4c0"
TASKS = ("protein_protein", "antibody_antigen", "protein_peptide")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sources(row):
    return [row["catalog_url"], row["reference_url"], *(BASE + k for k in row["alignments"].split())]


def inventory():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        require(sha((HERE / name).read_bytes()) == digest, name)
    roster = (HERE / "roster.txt").read_bytes()
    require(sha(roster) == ROSTER, "roster.txt")
    ids = [(line.split()[0], code) for line in roster.decode().splitlines() for code in line.split()[1:]]
    rows = read("manifest.csv")
    require(ids == [(r["group"], r["code"]) for r in rows], "roster order")
    require(collections.Counter(r["group"] for r in rows) == COUNTS, "group counts")
    require(len({r["code"] for r in rows}) == len(ids), "repeated target")
    require(not ({r["pdb_id"] for r in rows} & set((HERE.parent / "subset.txt").read_text().split())), "December overlap")
    res = read("resources.csv")
    files = {x["source"]: x for x in res}
    require(len(files) == len(res) == 764, "resource inventory")
    require(set(files) == {url for r in rows for url in sources(r)}, "resource list")
    req = collections.Counter((z["pdb_id"], z["task"]) for z in read("requested.csv"))
    totals = json.loads((HERE / "totals.json").read_bytes())
    for r in rows:
        name = r["pdb_id"]
        require(name == r["code"] + "-assembly1" and int(r["tokens"]) > 0, name)
        use = r["group"] in GROUPS
        require(use == (r["included"] == "1") == bool(r["input_sha256"]), name)
        for k in ("catalog", "reference"):
            require(files[r[k + "_url"]]["sha256"] == r[k + "_sha256"], name)
        require(all(req[name, t] == int(r[t]) for t in TASKS), name)
    for group, d in totals.items():
        part = [r for r in rows if r["group"] == group]
        used = {f for r in part for f in sources(r)}
        require(len(part) == d["count"] and len(used) == d["sources"], group)
        require(sum(int(files[f]["bytes"]) for f in used) == d["source_bytes"], group)
        require(sum(int(r[t]) for r in part for t in TASKS) == d["requests"], group)
    return rows, files, totals


def save(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"Existing file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def resource(url, files, cache, download):
    require(url.startswith(BASE), url)
    path = cache / url[len(BASE):]
    local = path.is_file()
    if local:
        b = path.read_bytes()
    else:
        require(download, f"Missing in cache: {path}")
        with urlopen(url, timeout=60) as response:
            b = response.read()
    meta = files[url]
    require(len(b) == int(meta["bytes"]) and sha(b) == meta["sha256"], url)
    if not local:
        save(path, b)
    return b


def job_bytes(row, get):
    """The layout preserves the kit's chain labels and grouping, including symmetry copies."""
    name = row["pdb_id"]
    chains = json.loads(get(row["catalog_url"]))["queries"][row["query"]]["chains"]
    entries, proteins, paths = [], [], []
    for kind, ids, item in json.loads(row["layout"]):
        if kind == "ligand":
            fields = dict(id=ids, ccdCodes=item)
        else:
            chain = chains[item]
            require(chain["molecule_type"].lower() == kind, name)
            fields = dict(id=ids, sequence=chain["sequence"], modifications=[])
            if kind == "rna":
                fields["unpairedMsa"] = None
            if kind == "protein":
                fields.update(unpairedMsa=None, pairedMsa=None, templates=None)
                proteins.append(fields)
                prefix, = chain["main_msa_file_paths"]
                paths.append(prefix + "/cfdb_hits.a3m")
        entries.append({kind: fields})
    require(paths == row["alignments"].split(), name)
    job = dict(dialect="alphafold3", version=2, name=name, sequences=entries,
               modelSeeds=["42", "66", "101", "2024", "8888"], userCCD=None)
    require(sha(json.dumps(job, indent=1).encode()) == row["template_sha256"], f"{name} layout")
    legacy = row["group"] == "dev6"
    for protein, path in zip(proteins, paths):
        text = get(BASE + path).decode("utf-8")
        query = "".join(text.split(">", 2)[1].splitlines()[1:])
        require(text.startswith(">") and query == protein["sequence"], f"{name} query in {path}")
        protein.update(unpairedMsa=text, pairedMsa="", templates=[])
        if legacy:
            del protein["modifications"]
    job["modelSeeds"] = [1]
    if legacy:
        job = dict(name=name, modelSeeds=[1], sequences=entries, dialect="alphafold3", version=1)
    data = json.dumps(job, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
    require(len(data) == int(row["input_bytes"]) and sha(data) == row["input_sha256"], f"{name} JSON")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    ap.add_argument("--cache", type=Path, help="public source tree, rooted at benchmarking/")
    ap.add_argument("--download", action="store_true", help="retrieve missing public source files")
    ap.add_argument("--out", type=Path, help="new output directory for these groups")
    a = ap.parse_args()
    if (a.download or a.out) and not a.cache:
        ap.error("--download and --out require --cache")
    if len(set(a.groups)) != len(a.groups):
        ap.error("choose each group once")
    rows, files, totals = inventory()
    chosen = [r for r in rows if r["group"] in a.groups]
    needed = {url for r in chosen for url in sources(r)}
    size = sum(int(files[u]["bytes"]) for u in needed)
    print(f"Manifest verified. Selected {len(chosen)} assemblies, {len(needed)} sources, {size:,} bytes.")
    if not a.cache:
        return
    if a.out:
        require(a.out.resolve() != a.cache.resolve(), "Use a separate directory for output.")
        require(not a.out.exists() or not any(a.out.iterdir()), "Use a new or empty output directory.")

    def get(url):
        return resource(url, files, a.cache, a.download)

    for group in a.groups:
        part = [r for r in chosen if r["group"] == group]
        combined = hashlib.sha256()
        for row in part:
            name = row["pdb_id"]
            ref = get(row["reference_url"])
            data = job_bytes(row, get)
            combined.update(data)
            if a.out:
                save(a.out / "structures" / (name + ".cif"), ref)
                save(a.out / "inputs" / (name + ".json"), data)
        require(combined.hexdigest() == totals[group]["input_sha256"], group)
        print(group, len(part), combined.hexdigest())
    if a.out:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["pdb_id", "tokens"])
        w.writerows((r["pdb_id"], r["tokens"]) for r in chosen)
        save(a.out / "manifest.csv", buf.getvalue().encode())
        for group in a.groups:
            text = "".join(r["pdb_id"] + "\n" for r in chosen if r["group"] == group)
            save(a.out / (group + ".txt"), text.encode())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError) as exc:
        sys.exit(str(exc))
