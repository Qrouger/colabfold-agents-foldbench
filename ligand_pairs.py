"""Score the kit's selected poses with FoldBench v1.1 without rewriting a run."""
import importlib
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import pool
    from .foldbench_eval import top_samples
else:
    import pool
    from foldbench_eval import top_samples


def evaluator(checkout, ost):
    # Load code only from a checkout explicitly named on the command line.
    root = Path(checkout).resolve()
    source = root / "evaluation/eval_by_ost.py"
    if not source.is_file():
        raise ValueError(f"{source}: --joint needs a FoldBench v1.1 checkout")
    executable = Path(ost).resolve() / "ost"
    if not executable.is_file():
        raise ValueError(f"{executable}: --ost needs the bin directory containing OpenStructure 2.8.0")
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("evaluation.eval_by_ost")
    except ModuleNotFoundError as exc:
        raise ValueError(f"FoldBench dependency {exc.name} missing. Use the scorer Python environment.") from exc
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve() != source or "ligand_success" not in getattr(module, "OST_METRICS", {}).get("ligand", ()):
        raise ValueError(f"{root}: need FoldBench v1.1 with joint ligand success")
    os.environ["FOLDBENCH_OST"] = str(executable)
    return module


def evaluate(module, model, native, sites, work):
    """Give every scored site in this target to the same one-to-one assignment."""
    detail = Path(work) / "scores.json"
    # Only a fresh detail file can establish a same-copy hit. The old cached
    # assignments lack the other possible pairings.
    detail.unlink(missing_ok=True)
    result = module.evaluate_structure(model, native, detail, mode="ligand", actions_dir=work)
    if result.returncode or not module.complete_ost_detail(detail, "ligand"):
        raise ValueError(f"{model}: no complete ligand pair table from OpenStructure. "
                         + result.stderr.decode(errors="replace").strip()[-400:])
    chains = list(dict.fromkeys(site[2] for site in sites))
    scores = {}
    for key in sites:
        rmsd, _, pli, hit = module.get_ligand_value(detail, key[1], key[2], chains)
        if hit is None:
            continue
        if (hit not in (0, 1) or (rmsd is not None and (not math.isfinite(rmsd) or rmsd < 0))
                or (pli is not None and (not math.isfinite(pli) or not 0 <= pli <= 1))):
            raise ValueError(f"{model}: invalid FoldBench ligand result for {key}")
        # The two scalar scores are separately optimized. Only the joint flag
        # guarantees that a single reference/model pair cleared both cutoffs.
        scores[key] = (rmsd, pli, hit)
    return scores


class Joint:
    def __init__(self, checkout, truth, ost):
        self.module = evaluator(checkout, ost)
        self.truth = Path(truth).resolve()
        self.sites = {}
        with (Path(checkout) / "targets/interface_protein_ligand.csv").open(newline="") as f:
            for row in pool.score_reader(f):
                key = tuple(row[name] for name in ("pdb_id", "native_chain_id_1", "native_chain_id_2", "ligand_id"))
                self.sites.setdefault(key[0], []).append(key)

    def top(self, run, wanted):
        ev = Path(run) / "eval"
        with (ev / "run/prediction_reference.csv").open(newline="") as f:
            best, _ = top_samples(pool.selected(pool.score_reader(f), wanted))
        out = {}
        total = 0
        with TemporaryDirectory() as work:
            for target, sites in self.sites.items():
                if target not in wanted:
                    continue
                total += len(sites)
                if target not in best:
                    continue
                seed, sample = best[target]
                model = ev / "post" / f"{target}_seed{seed}_sample{sample}.cif"
                if not model.is_file():
                    raise ValueError(f"{model}: joint scoring needs the selected CIF on both sides. "
                                     "Use runs processed by score.py. Published summary tables alone are insufficient.")
                native = self.truth / f"{target}.cif"
                if not native.is_file():
                    raise ValueError(f"{native}: missing reference structure")
                out.update(evaluate(self.module, model.resolve(), native, sites, work))
        print(f"{run}: {len(out)}/{total} ligand sites scored on top-ranked samples", file=sys.stderr)
        return out
