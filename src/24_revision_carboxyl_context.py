#!/usr/bin/env python3
"""Common fixed-epoch inputs and molecule-level carboxylic-acid analyses."""
import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(os.environ.get("UMAMITASTE_ROOT", Path(__file__).resolve().parents[1]))
REVISION = ROOT / "results/molecular_diversity_revision"
FIXED = REVISION / "epoch100_fixed"
ACID = "C(=O)[OX2H1]"
CARBOXYLATE = "C(=O)[O-]"
AMINE = "[N;!a;X3,X4;!$(N-[C,S,P]=[O,S,N]);!$(N#*)]"
AMIDE = "C(=O)[#7]"
ALPHA = "[CX3](=[OX1])([$([OX2H1]),$([O-])])-[CX4]-[N;!a;X3,X4;!$(N-[C,S,P]=[O,S,N])]"
HYDROXY = "[CX3](=[OX1])([$([OX2H1]),$([O-])])-[CX4]-[OX2H1]"
OTHER_ACIDS = {
    "sulfonic_acid": "[#6]S(=O)(=O)[$([OX2H1]),$([O-])]",
    "phosphorus_acid": "P(=O)[$([OX2H1]),$([O-])]",
    "sulfate_acid": "[#6]OS(=O)(=O)[$([OX2H1]),$([O-])]",
}


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def query(smarts):
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        raise ValueError(smarts)
    return pattern


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)


def txt(indices):
    return ";".join(map(str, sorted(indices)))


def idx(value):
    return tuple(int(token) for token in str(value).split(";") if token)


def load():
    folder = ROOT / "data/processed"
    sources = pd.concat([pd.read_csv(folder / f, dtype={"ID": str}, keep_default_na=False)
                         for f in ("umami_positive_final.csv", "negative_primary_final.csv")], ignore_index=True)
    sources["smiles"] = sources.ml_SMILES.map(canonical)
    metadata = ["smiles", "ID", "Name", "original_SMILES", "CAS number", "PubChem CID",
                "Taste", "Class taste", "Reference", "merged_IDs", "merged_References"]
    mol = pd.read_csv(FIXED / "epoch100_oof_molecule_ig.csv")
    mol["label"] = mol.label.astype(int)
    mol = mol.merge(sources[metadata], on="smiles", validate="one_to_one")
    folds = pd.read_csv(ROOT / "data/kmol/full_primary/scaffold_cv/scaffold_fold_assignments.csv", keep_default_na=False)
    mol = mol.merge(folds[["row_id", "smiles", "fold", "murcko_scaffold"]].rename(columns={"row_id": "dataset_id"}),
                    on=["dataset_id", "smiles", "fold"], validate="one_to_one")
    fields = ["dataset_id", "fold", "smiles", "atom_index", "atomic_number", "formal_charge",
              "is_aromatic", "signed_ig", "abs_ig"]
    new = pd.read_csv(FIXED / "epoch100_oof_atom_ig.csv", usecols=fields)
    old = pd.read_csv(ROOT / "data/ig/analysis/oof_atom_ig_master.csv", usecols=fields)
    order = ["dataset_id", "atom_index"]
    new = new.sort_values(order).reset_index(drop=True)
    old = old.sort_values(order).reset_index(drop=True)
    pd.testing.assert_frame_equal(new[fields[:-2]], old[fields[:-2]])
    old_mol = pd.read_csv(ROOT / "data/ig/analysis/oof_molecule_ig_master.csv",
                          usecols=["dataset_id", "input_probability", "ig_total", "fold", "smiles", "label"])
    mol = mol.merge(old_mol, on=["dataset_id", "fold", "smiles", "label"], suffixes=("", "_old"), validate="one_to_one")
    for column, atoms in [("total_abs_ig", new), ("total_abs_ig_old", old)]:
        mol[column] = mol.dataset_id.map(atoms.groupby("dataset_id").abs_ig.sum())
    mol["correct"] = mol.input_probability.ge(.5).eq(mol.label)
    mol["correct_old"] = mol.input_probability_old.ge(.5).eq(mol.label)
    if len(mol) != 2394 or mol.label.sum() != 74 or len(new) != 57021 or not mol.dataset_id.is_unique:
        raise ValueError("Unexpected fixed-epoch dataset coverage")
    molecules = {row.dataset_id: Chem.MolFromSmiles(row.smiles) for row in mol.itertuples()}
    for key, frame in new.groupby("dataset_id"):
        structure = molecules[key]
        expected = [(a.GetIdx(), a.GetAtomicNum(), a.GetFormalCharge(), int(a.GetIsAromatic())) for a in structure.GetAtoms()]
        actual = list(frame[["atom_index", "atomic_number", "formal_charge", "is_aromatic"]].itertuples(index=False, name=None))
        if expected != actual:
            raise ValueError(f"RDKit index ordering differs at dataset_id {key}")
    return mol.set_index("dataset_id", drop=False), new, old, molecules


def save(out, name, value):
    with (out / name).open("x", encoding="utf-8") as f:
        if isinstance(value, pd.DataFrame):
            value.to_csv(f, index=False)
        else:
            f.write(value)


def split_ig(atoms, which, total):
    part = atoms.loc[sorted(which)]
    signed, absolute = part.signed_ig.sum(), part.abs_ig.sum()
    return dict(n_atoms=len(part), signed_sum=signed, mean_signed=part.signed_ig.mean(),
                absolute_sum=absolute, absolute_fraction=absolute / total if total else np.nan,
                normalized_signed=signed / total if total else np.nan)


def comparison(frame, metric, test=False, seed=38417):
    positive = frame.loc[frame.label.eq(1), metric].dropna().to_numpy()
    negative = frame.loc[frame.label.eq(0), metric].dropna().to_numpy()
    x = np.median(positive) if len(positive) else np.nan
    y = np.median(negative) if len(negative) else np.nan
    result = dict(metric=metric, n_umami=len(positive), n_non_umami=len(negative),
                  umami_median=x, non_umami_median=y, median_difference=x-y)
    for vector, name in ((positive, "umami"), (negative, "non_umami")):
        result[f"{name}_q25"], result[f"{name}_q75"] = np.quantile(vector, [.25, .75]) if len(vector) else (np.nan, np.nan)
    if test and len(positive) >= 5 and len(negative) >= 10:
        u, p = mannwhitneyu(positive, negative)
        rng = np.random.default_rng(seed)
        draw_p = rng.choice(positive, size=(2500, len(positive)), replace=True)
        draw_n = rng.choice(negative, size=(2500, len(negative)), replace=True)
        ci = np.quantile(np.median(draw_p, axis=1)-np.median(draw_n, axis=1), [.025, .975])
        result.update(mw_u=u, p_value=p, cliffs_delta=2*u/(len(positive)*len(negative))-1,
                      bootstrap_low=ci[0], bootstrap_high=ci[1], inference="exploratory")
    else:
        result.update(mw_u=np.nan, p_value=np.nan, cliffs_delta=np.nan,
                      bootstrap_low=np.nan, bootstrap_high=np.nan, inference="descriptive")
    return result


def nearest(distance, center, candidates):
    values = [int(distance[center, i]) for i in candidates if i != center and distance[center, i] < 1000000]
    return min(values, default=np.nan)


def stage2(out, data):
    mol, atoms, _, structures = data
    acid_query, anion_query, amine_query, amide_query, alpha_query, hydroxy_query = map(
        query, (ACID, CARBOXYLATE, AMINE, AMIDE, ALPHA, HYDROXY))
    acid_patterns = {key: query(val) for key, val in OTHER_ACIDS.items()}
    by_id = {key: g.set_index("atom_index") for key, g in atoms.groupby("dataset_id")}
    instances, local_env, molecule_rows, pooled = [], [], [], []
    for key, structure in structures.items():
        acid = structure.GetSubstructMatches(acid_query)
        anion = structure.GetSubstructMatches(anion_query)
        if not acid and not anion:
            continue
        source = mol.loc[key]
        values = by_id[key]
        distance = Chem.GetDistanceMatrix(structure)
        amines = {x[0] for x in structure.GetSubstructMatches(amine_query) if structure.GetAtomWithIdx(x[0]).GetFormalCharge() <= 1}
        amides = {x[2] for x in structure.GetSubstructMatches(amide_query)}
        alpha = {x[0] for x in structure.GetSubstructMatches(alpha_query)}
        hydroxy = {x[0] for x in structure.GetSubstructMatches(hydroxy_query)}
        aromatic = {a.GetIdx() for a in structure.GetAtoms() if a.GetIsAromatic()}
        others = [key for key, pattern in acid_patterns.items() if structure.HasSubstructMatch(pattern)]
        centers = {x[0] for x in acid}
        acid_members = {index for hit in acid for index in hit}
        union_members = {index for hit in (*acid, *anion) for index in hit}
        common = dict(dataset_id=key, compound_id=source.ID, name=source.Name, smiles=source.smiles,
                      label=source.label, fold=source.fold, scaffold=source.murcko_scaffold,
                      input_probability=source.input_probability, total_absolute_ig=source.total_abs_ig)
        pooled.append(dict(**common, n_carboxylic_acid=len(centers), n_carboxylate=len({hit[0] for hit in anion}),
                           **split_ig(values, union_members, source.total_abs_ig)))
        if not acid:
            continue
        molecule_rows.append(dict(**common, n_acids=len(centers), n_acid_smarts_matches=len(acid), amino_acid_like=bool(alpha),
                                  **split_ig(values, acid_members, source.total_abs_ig)))
        for c, carbonyl_o, acid_o in acid:
            direct = any(a.GetIsAromatic() for a in structure.GetAtomWithIdx(c).GetNeighbors())
            carbon_attach = any(a.GetAtomicNum() == 6 for a in structure.GetAtomWithIdx(c).GetNeighbors())
            category = (
                "alpha-amino acid-associated" if c in alpha else
                "amino-acid side-chain / additional acid" if alpha else
                "direct aromatic" if direct else
                "aliphatic dicarboxylic" if carbon_attach and len(centers) == 2 else
                "alpha-hydroxycarboxylic" if c in hydroxy else
                "other aliphatic" if carbon_attach else "other"
            )
            instance = dict(**common, carbonyl_index=c, carbonyl_o_index=carbonyl_o, acid_o_index=acid_o,
                            acid_atom_indices=txt({c, carbonyl_o, acid_o}), category=category,
                            alpha_amino=c in alpha, amino_acid_like=bool(alpha), n_acids=len(centers),
                            is_dicarboxylic=len(centers)==2, aromatic_direct=direct,
                            aromatic_aliphatic="aromatic" if direct else "aliphatic" if carbon_attach else "other",
                            n_carboxylate=len(anion), other_acids=";".join(others), alpha_hydroxy=c in hydroxy,
                            distance_amine=nearest(distance, c, amines), distance_amide_n=nearest(distance, c, amides),
                            distance_carboxyl=nearest(distance, c, centers), distance_aromatic=nearest(distance, c, aromatic),
                            **split_ig(values, {c, carbonyl_o, acid_o}, source.total_abs_ig))
            instances.append(instance)
            bit_info = {}
            rdMolDescriptors.GetMorganFingerprint(structure, 3, fromAtoms=[c], bitInfo=bit_info,
                                                  includeRedundantEnvironments=True)
            identifiers = {radius: bit_id for bit_id, events in bit_info.items() for center, radius in events if center == c}
            for radius in (1, 2, 3):
                env = {i for i, d in enumerate(distance[c]) if d <= radius}
                arr = [structure.GetAtomWithIdx(i) for i in env]
                local_env.append(dict(dataset_id=key, compound_id=source.ID, label=source.label, carbonyl_index=c,
                                      acid_o_index=acid_o, radius=radius, counts_c=sum(a.GetAtomicNum()==6 for a in arr),
                                      counts_n=sum(a.GetAtomicNum()==7 for a in arr),
                                      counts_o=sum(a.GetAtomicNum()==8 for a in arr),
                                      counts_s=sum(a.GetAtomicNum()==16 for a in arr),
                                      aromatic_count=sum(a.GetIsAromatic() for a in arr),
                                      formal_charge=sum(a.GetFormalCharge() for a in arr),
                                      local_smiles=Chem.MolFragmentToSmiles(structure, atomsToUse=sorted(env), rootedAtAtom=c),
                                      morgan_environment_id=identifiers.get(radius), atom_indices=txt(env)))
    inst, env, molecules, combined = map(pd.DataFrame, (instances, local_env, molecule_rows, pooled))
    if molecules.label.value_counts().to_dict() != {0:544, 1:18} or len(env) != 3*len(inst):
        raise ValueError("Carboxylic-acid carrier or local-environment mismatch")
    existing = pd.read_csv(FIXED / "epoch100_functional_group_molecule_ig.csv").query("functional_group=='carboxylic_acid'")
    verify = molecules.merge(existing, on="dataset_id", validate="one_to_one")
    if len(verify) != len(molecules) or not np.allclose(verify.signed_sum, verify.signed_ig_sum):
        raise ValueError("Carboxylic-acid IG does not match fixed-epoch stage 0 sensitivity")
    context_metrics = ["signed_sum", "normalized_signed"]
    stats = []
    for category, group in inst.groupby("category"):
        scientific = group.groupby(["dataset_id", "label"], as_index=False)[context_metrics].mean()
        for metric in context_metrics:
            row = comparison(scientific, metric, test=True)
            row.update(category=category, n_instances_umami=int(group.label.sum()),
                       n_instances_non_umami=int(group.label.eq(0).sum()),
                       instance_umami_median=group.loc[group.label.eq(1), metric].median(),
                       instance_non_umami_median=group.loc[group.label.eq(0), metric].median())
            stats.append(row)
    stat = pd.DataFrame(stats)
    bh = module(ROOT / "src/12_compare_functional_group_ig.py").bh_fdr
    keep = stat.p_value.notna()
    stat.loc[keep, "q_bh_context_family"] = bh(stat.loc[keep, "p_value"].to_numpy())
    overall = []
    summary_metrics = ["signed_sum", "mean_signed", "normalized_signed", "absolute_fraction"]
    shared = molecules.groupby("scaffold").label.nunique()
    strata = [("acid_only", molecules, True), ("acid_or_carboxylate", combined, True),
              ("shared_scaffold_only", molecules[molecules.scaffold.isin(shared[shared > 1].index)], False)]
    for fold in sorted(molecules.fold.unique()):
        strata.extend([(f"fold_{fold}", molecules[molecules.fold.eq(fold)], False),
                       (f"leave_fold_{fold}_out", molecules[molecules.fold.ne(fold)], False)])
    for name, subset in (("acid_count_1", molecules[molecules.n_acids.eq(1)]), ("acid_count_2", molecules[molecules.n_acids.eq(2)]),
                         ("acid_count_3_plus", molecules[molecules.n_acids.ge(3)])):
        strata.append((name, subset, False))
    for scaffold in (molecules[molecules.label.eq(1)].scaffold.value_counts().index[:3]):
        strata.append((f"leave_scaffold_out:{scaffold or '(acyclic)'}", molecules[molecules.scaffold.ne(scaffold)], False))
    strata += [(f"score_{lo:g}_to_{hi:g}", molecules[molecules.input_probability.ge(lo)&molecules.input_probability.lt(hi)], False)
               for lo, hi in ((0,.1),(.1,.5),(.5,1.01))]
    for subset, group, test in strata:
        for metric in summary_metrics:
            overall.append(dict(analysis="label_comparison", subset=subset, **comparison(group, metric, test)))
    for name, group in [("all", molecules), ("umami", molecules[molecules.label.eq(1)]), ("non_umami", molecules[molecules.label.eq(0)])]:
        for covariate in ("input_probability", "total_absolute_ig", "n_acids"):
            for measure in ("signed_sum", "normalized_signed"):
                rho = spearmanr(group[covariate], group[measure]).statistic if group[covariate].nunique() > 1 else np.nan
                overall.append(dict(analysis="spearman_descriptive", subset=name, metric=measure, covariate=covariate,
                                    n_molecules=len(group), spearman_rho=rho, inference="descriptive"))
    sens = pd.DataFrame(overall)
    for name, frame in (
        ("instances", inst), ("local_environments", env), ("molecule_summary", molecules),
        ("context_statistics", stat), ("sensitivity", sens),
    ):
        save(out, f"02_carboxylic_acid_{name}.csv", frame)
    return inst, stat, sens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stage2(args.out, load())
