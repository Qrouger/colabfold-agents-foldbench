# Public FoldBench archive panel

The [full roster](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8287394099)
became public on January 1, 2027, before candidate selection. **No result on this panel
is blind.** The kit's [original 150](../subset.txt), their alignments and the accuracy
rules for [registered rounds](../rounds/README.md) stay separate. Do not pool their scores
with this panel. No predictions, performance results or pass criteria are included here.

| Group | Use | Assemblies | Protein–protein | Antibody–antigen | Protein–peptide |
|---|---|---:|---:|---:|---:|
| `dev6` | Previously discussed, ORBIT fixtures | 6 | 6 | 0 | 0 |
| `dev15` | Other previously discussed assemblies | 15 | 3 | 18 | 1 |
| `broad` | Other lengths | 192 | 154 | 68 | 9 |
| `stress` | 577–768 estimated tokens | 52 | 25 | 34 | 6 |
| **Included** | | **265** | **188** | **120** | **16** |

The 324 requests count rows in the three source tables, including repeat references across
tasks. The broad group has eight other requests (three DNA, one RNA, four ligand). Keep
them separate. [All requests](requested.csv) carry reference labels, which may differ
from input chain IDs. Record mapping, coverage, missing inputs, load failures and
unscorable rows. A matching file digest does not establish scoreability.

## Get the data

From the kit root, with Python 3.9 or later and its standard library, check the
manifest offline. This reads only tracked files.

```sh
python3 archive/inputs.py
```

For the 21 development assemblies, download the public sources once and check
their hashes before writing separate inputs and reference files.

```sh
python3 archive/inputs.py --groups dev6 dev15 --cache ../archive-cache --download --out ../archive-dev
```

Use the same command without `--groups dev6 dev15` and with a new output directory
to get all 265. The development inputs require 72 source files (50,120,984 bytes).
The four groups together use 739 distinct source files (467,642,013 bytes). Allow about 1 GB
for the full cache and output together. An interrupted download can reuse complete
cache files. Use a fresh output directory each time. For an offline check against
the full cache, omit `--download` and `--out`.

```sh
python3 archive/inputs.py --cache ../archive-cache
```

The output contains `manifest.csv`, `inputs/`, `structures/` and one list per
selected group. Use the output directory as the kit's `--data`, a group list as
`--subset` and its `structures/` directory as `--truth`. Keep independent run
directories. Pass comparison seeds explicitly. The fixture's `modelSeeds=[1]`
identifies the input bytes only. Compare the same hashes across
arms and keep all samples, ranks and failures. The six are already part of the 21.

## Sources and reconstruction

[OpenFold3's public archive](https://github.com/aqlaboratory/openfold-3-benchmarking)
supplies its March 2026 catalogs, `cfdb_hits.a3m` alignments and the deposited
assembly references. [FoldBench](https://github.com/BEAM-Labs/FoldBench/tree/4273f6877d82bd0b2fa476d1b2f34d121cbccc70/targets)
defines the task rows. The kit's [preparation code](../prepare.py) and
[manifest](../manifest.csv) at `85d84b75` define the job layout and estimated
tokens. Report observed token counts separately without moving assemblies across
groups. No new alignment search, pairing, template search or model run is needed
to reconstruct the files.

* [manifest.csv](manifest.csv) records each assembly, group, estimated tokens, query,
  source URLs, file hashes, alignment paths and chain layout. Each layout item
  records the component type, kit ID or IDs and a zero-based index in the catalog
  query's `chains` list. Ligand items carry the kit's CCD codes instead. This keeps
  the original copies and non-protein components even when catalog IDs differ.
* [resources.csv](resources.csv) gives exact URLs, byte counts and SHA-256 hashes,
  including the nine excluded assemblies for audit. Resolve the space-separated
  alignment paths under `https://openfold3-data.s3.amazonaws.com/benchmarking/`.
  The downloader selects only included rows.
* `template_sha256` checks the unaligned kit JSON before adding alignments.
  Each protein takes one unmodified alignment whose first sequence must match.
  The [six earlier fixtures](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8275728666)
  keep ORBIT's version 1 serialization. The other 259 use the kit's version 2 layout.
  `input_sha256` covers the complete compact UTF-8 JSON and one final LF.
  [totals.json](totals.json) hashes those bytes concatenated in manifest order
  within each included group, without another separator.
* [roster.txt](roster.txt) reproduces the six public lines byte for byte.
  Every key ends in `-assembly1` in the manifest. [SHA256SUMS](SHA256SUMS)
  covers the six tracked data files.

## Exclusions and scope

The kit lists 1,522 assemblies. Outside the original 150, 343 have at least two
protein chains and one of the three protein tasks. An initial screen left 304
after earlier mentions and exact-chain overlap checks, 266 after excluding modified
inputs and 258 after excluding chains shared between candidates. This checks exact
identity only. It does not establish homology independence.

Of these 258, three lack a matching catalog entry, three differ in protein sequence
or copy count and `8ad2-assembly1` lacks the required alignment. See
[gaps.csv](gaps.csv) for the seven and the four other earlier mentions outside
the development panel that did not qualify. No substitutes were added.

The [original 251](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8284456679)
comprised 199 broad and 52 stress assemblies. Seven broad assemblies mentioned
before release are retained as `prior7` and excluded. Of 27 separate prior mentions,
23 matched the archive. Both members of an exact-chain overlap (`8pmz`, `8pn0`)
are recorded as `overlap2` and excluded. That leaves 21 development assemblies.
Neither exclusion group is part of any download or scoring list.
