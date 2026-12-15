#!/usr/bin/env python3
"""Prepare fixed-epoch export configs and compare them with the archived IG."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, cohen_kappa_score, confusion_matrix, precision_score,
    recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
OLD = "archived"
NEW = "epoch100"
CONTROL = "archived_cpu"
KEYS = ["dataset_id", "fold", "smiles", "label"]
ATOM_KEYS = KEYS + ["atom_index", "atomic_number", "formal_charge", "is_aromatic"]
PAIR_METRICS = {
    "specific_signed_sum": "specific_signed_sum",
    "specific_signed_mean_per_atom": "specific_signed_mean",
    "specific_signed_fraction_total_abs": "specific_signed_fraction_of_total_abs",
    "specific_abs_fraction": "specific_abs_fraction",
}
PAIR_SUBSETS = {
    "unique_compounds": "unique_compound_pair",
    "same_fold": "same_fold",
    "unique_and_same_fold": "unique_and_same_fold",
}


def audit_module():
    path = ROOT / "src/22_audit_full_primary.py"
    spec = importlib.util.spec_from_file_location("full_primary_audit", path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


audit = audit_module()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def prepare(out, archived_cpu):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for row in audit.read("checkpoints").itertuples(index=False):
        source = ROOT / f"configs/kmol/ig_full_primary/ig_fold_{row.fold}.json"
        cfg = json.loads(source.read_text())
        if cfg["test_split"] != f"fold_{row.fold}" or cfg["epochs"] != 100 or cfg["checkpoint_path"] != row.selected_checkpoint:
            raise ValueError(f"Source config is inconsistent for fold {row.fold}")
        original = Path(row.selected_checkpoint)
        fixed = original.with_name("checkpoint.100.pt")
        checkpoint = original if archived_cpu else fixed
        cfg.update(checkpoint_path=str(checkpoint), output_path=str(out / "kmol_logs" / f"fold_{row.fold}"), use_cuda=False)
        with (out / f"ig_fold_{row.fold}.json").open("x") as stream:
            json.dump(cfg, stream, indent=2)
        records.append(dict(fold=row.fold, test_split=cfg["test_split"], original_epoch=row.selected_epoch,
                            export_epoch=row.selected_epoch if archived_cpu else 100,
                            checkpoint=str(checkpoint), checkpoint_sha256=digest(ROOT / checkpoint),
                            source_config=str(source.relative_to(ROOT)), source_config_sha256=digest(source),
                            device="cpu", ig_steps=100, output_target=0))
    audit.write(out, "checkpoint_manifest.csv", pd.DataFrame(records))


def export_tables(folder):
    atom = pd.concat([pd.read_csv(folder / f"fold_{fold}_atom_ig.csv") for fold in range(5)], ignore_index=True)
    mol = pd.concat([pd.read_csv(folder / f"fold_{fold}_molecule_ig_summary.csv") for fold in range(5)], ignore_index=True)
    return mol, atom


def validate(label, molecule, atom, previous_mol, previous_atom):
    molecule = molecule.sort_values("dataset_id")
    atom = atom.sort_values(["dataset_id", "atom_index"])
    pd.testing.assert_frame_equal(molecule[KEYS].reset_index(drop=True), previous_mol[KEYS].reset_index(drop=True))
    pd.testing.assert_frame_equal(atom[ATOM_KEYS].reset_index(drop=True), previous_atom[ATOM_KEYS].reset_index(drop=True))
    counts = atom.groupby("dataset_id").size().reindex(molecule.dataset_id)
    signed_sums = atom.groupby("dataset_id").signed_ig.sum().reindex(molecule.dataset_id)
    feature = np.array([json.loads(value) for value in atom.feature_ig_json])
    # The exporter computes completeness with a Torch reduction and ig_total
    # with a separate NumPy reduction of the same float32 feature array.
    completeness_matches = np.allclose(
        molecule.output_difference - molecule.ig_total, molecule.completeness_error, atol=5e-5)
    if not (
        feature.shape == (len(atom), 45)
        and np.isfinite(feature).all()
        and np.isfinite(molecule[["input_probability", "input_logit", "ig_total", "baseline_logit"]]).all().all()
        and molecule.n_steps.eq(100).all()
        and molecule.ig_method.eq("manual_trapezoidal_node_features").all()
        and np.array_equal(counts, molecule.n_atoms)
        and np.allclose(signed_sums, molecule.ig_total, atol=2e-5)
        and np.allclose(feature.sum(axis=1), atom.signed_ig, atol=2e-5)
        and np.allclose(np.abs(feature).sum(axis=1), atom.abs_ig, atol=2e-5)
        and np.allclose(expit(molecule.input_logit), molecule.input_probability, atol=1e-7)
        and completeness_matches
    ):
        raise ValueError(f"IG or probability validation failed for {label}")
    return molecule, atom


def write(out, name, rows):
    audit.write(out, name + ".csv", rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows))


def molecule_tables(old_mol, old_atom, new_mol, new_atom):
    old_fields = ["input_probability", "input_logit", "baseline_logit", "output_difference",
                  "ig_total", "abs_completeness_error", "relative_completeness_error"]
    joined = old_mol[KEYS + ["n_atoms"] + old_fields].merge(
        new_mol[["dataset_id"] + old_fields], on="dataset_id", suffixes=("_archived", "_epoch100"),
        validate="one_to_one",
    )
    for prefix, atoms in ((OLD, old_atom), (NEW, new_atom)):
        joined[f"total_absolute_ig_{prefix}"] = joined.dataset_id.map(atoms.groupby("dataset_id").abs_ig.sum())
        joined[f"prediction_{prefix}"] = joined[f"input_probability_{prefix}"].ge(0.5).astype(int)
        joined[f"correct_{prefix}"] = joined[f"prediction_{prefix}"].eq(joined.label)
    joined["probability_delta"] = joined.input_probability_epoch100 - joined.input_probability_archived
    joined["logit_delta"] = joined.input_logit_epoch100 - joined.input_logit_archived
    joined["prediction_changed"] = joined.prediction_archived.ne(joined.prediction_epoch100)
    return joined


def prediction_metrics(frame):
    rows = []
    for subset, group in [("pooled", frame)] + [(f"fold_{fold}", sub) for fold, sub in frame.groupby("fold")]:
        for name in (OLD, NEW):
            label = group.label
            prob = group[f"input_probability_{name}"]
            pred = group[f"prediction_{name}"]
            tn, fp, fn, tp = confusion_matrix(label, pred, labels=[0, 1]).ravel()
            rows.append(dict(checkpoint=name, subset=subset, n=len(group), n_umami=int(label.sum()),
                             roc_auc=roc_auc_score(label, prob), pr_auc=average_precision_score(label, prob),
                             accuracy=accuracy_score(label, pred), balanced_accuracy=balanced_accuracy_score(label, pred),
                             precision=precision_score(label, pred, zero_division=1), recall=recall_score(label, pred),
                             kappa=cohen_kappa_score(label, pred), brier=brier_score_loss(label, prob),
                             tn=tn, fp=fp, fn=fn, tp=tp))
    performance = pd.DataFrame(rows)
    metrics = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "precision", "recall", "kappa", "brier"]
    means = []
    for name, group in performance.loc[performance.subset.ne("pooled")].groupby("checkpoint"):
        for metric in metrics:
            means.append(dict(checkpoint=name, metric=metric, fold_mean=group[metric].mean(),
                              reported_halfwidth=1.96 * group[metric].std(ddof=0) / np.sqrt(len(group))))
    return performance, pd.DataFrame(means)


def compare_atom_ig(first, second, name):
    x = first.signed_ig.to_numpy()
    y = second.signed_ig.to_numpy()
    a = first.abs_ig.to_numpy()
    b = second.abs_ig.to_numpy()
    old_n = first.signed_ig_norm.to_numpy()
    new_n = second.signed_ig_norm.to_numpy()
    diff = np.abs(x - y)
    return dict(comparison=name, n_atoms=len(x), signed_spearman=spearmanr(x, y).statistic,
                normalized_signed_spearman=spearmanr(old_n, new_n).statistic,
                absolute_spearman=spearmanr(a, b).statistic,
                signed_median_absolute_difference=np.median(diff),
                signed_p95_absolute_difference=np.quantile(diff, 0.95),
                signed_max_absolute_difference=diff.max(),
                abs_p95_absolute_difference=np.quantile(np.abs(a - b), 0.95),
                n_atom_sign_changes=np.count_nonzero(x * y < 0))


def group_comparison(new_atom):
    existing = audit.module("12_compare_functional_group_ig.py")
    prior = audit.read("group_stats")
    columns = ["dataset_id", "atom_index", "canonical_smiles", "is_umami_positive", "functional_group"]
    label_source = ROOT / "data/ig/functional_group_compare/all_functional_group_long.csv"
    memberships = pd.read_csv(label_source, usecols=columns)
    updated = memberships.merge(new_atom[["dataset_id", "atom_index", "signed_ig", "abs_ig"]],
                                on=["dataset_id", "atom_index"], how="left", validate="many_to_one")
    if updated.signed_ig.isna().any() or updated[["dataset_id", "atom_index"]].drop_duplicates().shape[0] != len(new_atom):
        raise ValueError("Frozen functional group memberships cannot be mapped to all atoms")
    per_molecule = (
        updated.groupby(["dataset_id", "functional_group", "canonical_smiles", "is_umami_positive"], as_index=False)
        .agg(signed_ig_sum=("signed_ig", "sum"), abs_ig_sum=("abs_ig", "sum"))
    )
    fixed = existing.ig_stats(per_molecule)
    comparison = prior.merge(fixed, on="functional_group", suffixes=("_archived", "_epoch100"), validate="one_to_one")
    for sample_count in ("n_umami_molecules", "n_nonumami_molecules"):
        if not comparison[f"{sample_count}_archived"].eq(comparison[f"{sample_count}_epoch100"]).all():
            raise ValueError("Functional group carrier counts have changed")
    return comparison, per_molecule


def acid_scale_comparison(previous_group, new_group, molecules):
    old = previous_group[previous_group.functional_group.eq("carboxylic_acid")]
    new = new_group[new_group.functional_group.eq("carboxylic_acid")]
    n_atoms = old.set_index("dataset_id").n_atoms_in_group
    per_molecule = []
    for variant, source in ((OLD, old), (NEW, new)):
        acid = source[["dataset_id", "signed_ig_sum", "abs_ig_sum"]].merge(
            molecules[["dataset_id", "fold", "label", f"total_absolute_ig_{variant}"]],
            on="dataset_id", validate="one_to_one")
        acid["mean_signed_per_group_atom"] = acid.signed_ig_sum / acid.dataset_id.map(n_atoms)
        denominator = acid[f"total_absolute_ig_{variant}"].replace(0, np.nan)
        acid["signed_fraction_of_total_absolute"] = acid.signed_ig_sum / denominator
        acid["absolute_fraction_of_total_absolute"] = acid.abs_ig_sum / denominator
        per_molecule.append(acid.assign(checkpoint=variant).rename(
            columns={f"total_absolute_ig_{variant}": "molecule_total_absolute_ig"}))
    stats = []
    for acid in per_molecule:
        variant = acid.checkpoint.iloc[0]
        subsets = [("all", acid)] + [(f"fold_{fold}", sub) for fold, sub in acid.groupby("fold")]
        for subset, sub in subsets:
            for measure in ("signed_ig_sum", "mean_signed_per_group_atom", "signed_fraction_of_total_absolute",
                            "absolute_fraction_of_total_absolute"):
                positive = sub.loc[sub.label.eq(1), measure].dropna()
                negative = sub.loc[sub.label.eq(0), measure].dropna()
                # Keep small fold subsets descriptive. The original raw IG q value is in the functional group table.
                u, p = mannwhitneyu(positive, negative, alternative="two-sided") if subset == "all" else (np.nan, np.nan)
                stats.append(dict(checkpoint=variant, subset=subset, measure=measure, n_umami=len(positive),
                                  n_non_umami=len(negative), umami_median=positive.median(),
                                  non_umami_median=negative.median(), p_unadjusted=p,
                                  cliffs_delta=2 * u / (len(positive) * len(negative)) - 1 if subset == "all" else np.nan))
    return pd.concat(per_molecule, ignore_index=True), pd.DataFrame(stats)


def pair_values(pairs, atom, mol):
    by_smiles = {key: sub.set_index("atom_index") for key, sub in atom.groupby("smiles")}
    meta = mol.set_index("smiles")
    calculated = pairs[["pair_id"]].copy()
    for role in ("umami", "nonumami"):
        rows = []
        for row in pairs.itertuples(index=False):
            smiles = getattr(row, f"{role}_smiles")
            all_atoms = by_smiles[smiles]
            part = all_atoms.loc[list(audit.indices(getattr(row, f"{role}_specific_atom_indices")))]
            common = all_atoms.loc[list(audit.indices(getattr(row, f"{role}_common_atom_indices")))]
            absolute = all_atoms.abs_ig.sum()
            stats = dict(specific_signed_sum=part.signed_ig.sum(), specific_signed_mean=part.signed_ig.mean(),
                         specific_signed_fraction_of_total_abs=part.signed_ig.sum() / absolute if absolute else np.nan,
                         specific_abs_fraction=part.abs_ig.sum() / absolute if absolute else np.nan,
                         common_signed_sum=common.signed_ig.sum(), input_probability=meta.loc[smiles, "input_probability"],
                         total_signed_ig=all_atoms.signed_ig.sum(), total_abs_ig=absolute)
            rows.append({f"{role}_{key}": value for key, value in stats.items()})
        calculated = pd.concat([calculated, pd.DataFrame(rows)], axis=1)
    return calculated


def pair_summary(old_atom, old_mol, new_atom, new_mol):
    pairs = audit.read("pairs", keep_default_na=False)
    subsets = audit.read("subsets").drop(columns=["positive_name", "negative_name", "similarity"])
    pair_info = pairs[["pair_id", "positive_name", "negative_name", "similarity", "umami_specific_atom_count",
                       "nonumami_specific_atom_count", "mcs_smarts", "umami_common_atom_indices",
                       "nonumami_common_atom_indices", "umami_specific_atom_indices",
                       "nonumami_specific_atom_indices"]].merge(subsets, on="pair_id", validate="one_to_one")
    old = pair_values(pairs, old_atom, old_mol)
    new = pair_values(pairs, new_atom, new_mol)
    for role in ("umami", "nonumami"):
        col = f"{role}_specific_signed_sum"
        if not np.allclose(old[col], pairs[col]):
            raise ValueError(f"Archived regional IG could not be reproduced for {role}")
    match = pair_info.merge(old.merge(new, on="pair_id", suffixes=("_archived", "_epoch100"),
                                     validate="one_to_one"), on="pair_id", validate="one_to_one")
    for name in (OLD, NEW):
        match[f"specific_signed_difference_{name}"] = (
            match[f"umami_specific_signed_sum_{name}"] - match[f"nonumami_specific_signed_sum_{name}"]
        )
    match["specific_signed_direction_changed"] = np.sign(match.specific_signed_difference_archived).ne(
        np.sign(match.specific_signed_difference_epoch100))
    sensitive = audit.module("17_matched_pair_sensitivity.py")
    stats = []
    for variant in (OLD, NEW):
        rows = []
        groups = [("all_pairs", match)] + [(name, match[match[col].eq(1)]) for name, col in PAIR_SUBSETS.items()]
        for name, frame in groups:
            for measure, value in PAIR_METRICS.items():
                u = f"umami_{value}_{variant}"
                n = f"nonumami_{value}_{variant}"
                valid = frame[[u, n]].dropna()
                rows.append(dict(checkpoint=variant, subset=name, metric=measure,
                                 n_umami_higher=int(valid[u].gt(valid[n]).sum()),
                                 n_ties=int(valid[u].eq(valid[n]).sum()),
                                 **sensitive.paired_wilcoxon(frame, u, n)))
        table = pd.DataFrame(rows)
        valid = table.p_value.notna()
        table.loc[valid, "fdr_q"] = sensitive.bh_fdr(table.loc[valid, "p_value"])
        stats.append(table)
    return match, pd.concat(stats, ignore_index=True)


def control_endpoints(archived_mol, archived_atom, control_mol, control_atom, groups, pair_stats):
    control_groups, _ = group_comparison(control_atom)
    control_pairs, control_stats = pair_summary(archived_atom, archived_mol, control_atom, control_mol)
    archived_class = archived_mol.set_index("dataset_id").input_probability.ge(0.5)
    control_class = control_mol.set_index("dataset_id").input_probability.ge(0.5).reindex(archived_class.index)
    effects = []
    for metric, old_column in (("carboxyl_signed_median_umami", "umami_signed_median"),
                               ("carboxyl_signed_median_non_umami", "nonumami_signed_median"),
                               ("carboxyl_signed_bh_q", "signed_mw_q")):
        original = groups.set_index("functional_group").loc["carboxylic_acid"]
        control = control_groups.set_index("functional_group").loc["carboxylic_acid"]
        effects.append(dict(metric=metric, archived=original[old_column + "_archived"],
                            archived_cpu=control[old_column + "_epoch100"], epoch100=original[old_column + "_epoch100"]))
    def wins(frame):
        return frame.query("subset == 'all_pairs' and metric == 'specific_signed_sum'").set_index("checkpoint").n_umami_higher
    effects.append(dict(metric="n_pairs_umami_specific_signed_ig_higher", archived=wins(pair_stats)[OLD],
                        archived_cpu=wins(control_stats)[NEW], epoch100=wins(pair_stats)[NEW]))
    if not archived_class.eq(control_class).all() or control_pairs.specific_signed_direction_changed.any():
        print("Warning: the archived checkpoint control changed predictions or pair directions.")
    return effects


def quality_summary(frame):
    rows = []
    facets = [("all", frame)] + [(f"fold_{fold}", part) for fold, part in frame.groupby("fold")]
    facets += [(label, part) for label, part in (("umami", frame[frame.label.eq(1)]),
                                                ("non_umami", frame[frame.label.eq(0)]))]
    for name, part in facets:
        for prefix in (OLD, NEW):
            err = part[f"abs_completeness_error_{prefix}"]
            relative = part[f"relative_completeness_error_{prefix}"]
            rows.append(dict(subset=name, checkpoint=prefix, n_molecules=len(part),
                             signed_median=part[f"ig_total_{prefix}"].median(),
                             absolute_median=part[f"total_absolute_ig_{prefix}"].median(),
                             completeness_abs_median=err.median(), completeness_abs_p95=err.quantile(.95),
                             completeness_relative_median=relative.median(), completeness_relative_p95=relative.quantile(.95),
                             n_prediction_flips=int(part.prediction_changed.sum())))
    return rows


def compare(folder, control, out):
    old_mol = audit.read("molecule").sort_values("dataset_id")
    old_atom = audit.read("atom").sort_values(["dataset_id", "atom_index"])
    new_mol, new_atom = validate(NEW, *export_tables(folder), old_mol, old_atom)
    control_mol, control_atom = validate(CONTROL, *export_tables(control), old_mol, old_atom)
    atom_metrics = [compare_atom_ig(old_atom, control_atom, "archived_cpu_vs_archived"),
                    compare_atom_ig(control_atom, new_atom, "epoch100_vs_archived_cpu"),
                    compare_atom_ig(old_atom, new_atom, "epoch100_vs_archived")]
    control_shift = []
    for comparison, a, b in (("archived_cpu_vs_archived", old_mol, control_mol),
                             ("epoch100_vs_archived_cpu", control_mol, new_mol)):
        for metric in ("input_probability", "input_logit", "ig_total"):
            diff = np.abs(a[metric].to_numpy() - b[metric].to_numpy())
            control_shift.append(dict(comparison=comparison, metric=metric, median_absolute_difference=np.median(diff),
                                      p95_absolute_difference=np.quantile(diff, .95), max_absolute_difference=diff.max()))
    molecule = molecule_tables(old_mol, old_atom, new_mol, new_atom)
    scores, means = prediction_metrics(molecule)
    groups, molecule_groups = group_comparison(new_atom)
    pairs, subsets = pair_summary(old_atom, old_mol, new_atom, new_mol)
    device_endpoints = control_endpoints(old_mol, old_atom, control_mol, control_atom, groups, subsets)
    acid, acid_stats = acid_scale_comparison(audit.read("groups"), molecule_groups, molecule)
    out.mkdir(parents=True, exist_ok=True)
    new_mol = new_mol.assign(predicted_umami=new_mol.input_probability.ge(0.5).astype(int))
    new_mol["correct"] = new_mol.predicted_umami.eq(new_mol.label)
    write(out, "epoch100_oof_predictions", new_mol[KEYS + ["input_logit", "input_probability", "predicted_umami", "correct"]])
    write(out, "epoch100_oof_molecule_ig", new_mol)
    write(out, "epoch100_oof_atom_ig", new_atom)
    write(out, "epoch100_functional_group_molecule_ig", molecule_groups)
    write(out, "prediction_and_molecule_ig_comparison", molecule)
    write(out, "prediction_metrics_by_fold", scores)
    write(out, "prediction_metrics_fold_mean", means)
    write(out, "atom_ig_agreement", atom_metrics)
    write(out, "device_control_agreement", control_shift)
    write(out, "device_control_endpoints", device_endpoints)
    write(out, "molecule_ig_completeness", quality_summary(molecule))
    write(out, "functional_group_comparison", groups)
    write(out, "carboxylic_acid_molecule_comparison", acid)
    write(out, "carboxylic_acid_scale_comparison", acid_stats)
    write(out, "matched_pair_comparison", pairs)
    write(out, "matched_pair_subset_comparison", subsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    config_task = tasks.add_parser("prepare")
    config_task.add_argument("--out", required=True, type=Path)
    config_task.add_argument("--archived-cpu", action="store_true")
    compare_task = tasks.add_parser("compare")
    compare_task.add_argument("--fixed-folds", required=True, type=Path)
    compare_task.add_argument("--archived-cpu-folds", required=True, type=Path)
    compare_task.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.out.resolve(), args.archived_cpu)
    else:
        compare(args.fixed_folds, args.archived_cpu_folds, args.out)
