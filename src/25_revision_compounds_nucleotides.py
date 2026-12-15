#!/usr/bin/env python3
"""Classify the positives and partition nucleotide-region attributions."""
from pathlib import Path
from importlib import import_module

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

core = import_module("24_revision_carboxyl_context")
DOMINANT = "O=c1[nH]cnc2c1ncn2C1CCCO1"
MOTIFS = {
    "carboxylic_acid": core.ACID, "carboxylate": core.CARBOXYLATE,
    "alpha_amino_acid_like": core.ALPHA, "amide": "[#6][CX3](=[OX1])[#7]",
    "ester": "[#6][CX3](=[OX1])[OX2][#6]", "carbamate": "N[C](=O)O[#6]",
    "phenol": "[OX2H]-c", "galloyl": "O=Cc1cc(O)c(O)c(O)c1",
    "sulfonic_acid": core.OTHER_ACIDS["sulfonic_acid"], "phosphate_existing": "P(=O)(O)(O)",
    "phosphate_ester": "[#6]-[OX2]-[P](=O)([O])[O]",
    "menthyl_like": "CC1CCC(C(C)C)CC1",
    "glycoside_like": "[O;R]1[C;R]([O;!R])[C;R][C;R]([O])[C;R]([O])[C;R]1",
}
COMPILED = {k: core.query(v) for k, v in MOTIFS.items()}
NATIVE = {"adenosine": "Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O",
          "guanosine": "Nc1nc2c(ncn2C2OC(CO)C(O)C2O)c(=O)[nH]1",
          "inosine": "O=c1[nH]cnc2c1ncn2C1OC(CO)C(O)C1O",
          "xanthosine": "O=c1[nH]c(=O)c2ncn(C3OC(CO)C(O)C3O)c2[nH]1",
          "uridine": "O=c1ccn(C2OC(CO)C(O)C2O)c(=O)[nH]1",
          "cytidine": "Nc1ccn(C2OC(CO)C(O)C2O)c(=O)n1",
          "thymidine": "Cc1cn(C2CC(O)C(CO)O2)c(=O)[nH]c1=O"}
TAUTOMERS = rdMolStandardize.TautomerEnumerator()
NATIVE_CANONICAL = {Chem.MolToSmiles(TAUTOMERS.Canonicalize(Chem.MolFromSmiles(smiles))): name
                    for name,smiles in NATIVE.items()}
PRIMARY_OVERRIDES = {
    "2929": ("Amino acid derivatives", "Alanine-derived pyridinium betaine with a carboxylate; no free amine"),
    "2932": ("Amino acid derivatives", "N-carboxymethyl alanine (strombine)"),
    "2933": ("Carbohydrates and derivatives", "Glucopyranoside of malic acid; two free carboxyl groups"),
    "3024": ("Esters", "Ethyl ester and menthyl carbamate; graph contains N in the carbamate"),
    "3057": ("Amino acid derivatives", "Ibotenic acid, heterocyclic side chain on alpha amino acid"),
    "3060": ("Amino acid derivatives", "Glutamine side-chain N-ethylamide (L-theanine)"),
    "3061": ("Amino acid derivatives", "Tricholomic acid, cyclic hydroxamate side chain"),
    "3067": ("Amides", "Benzamide plus methyl ester; primary class based on benzamide"),
    "3070": ("Amino acids", "Alpha-amino carboxylic acid with sulfonic-acid side chain"),
    "3075": ("Amino acid derivatives", "Tricholomate, cyclic side chain and alpha-amino carboxyl group"),
    "3077": ("Amino acid derivatives", "N-fructosyl glutamate"),
    "3078": ("Amino acid derivatives", "N-fructosyl pyroglutamate; no free alpha amine"),
    "3094": ("Amides", "Gluconamide linked to ethanolamine phosphate; lacks a nucleobase"),
    "3131": ("Polyphenols and phenolic acid derivatives", "Galloyl ester of quinic acid"),
}
TEA = "https://doi.org/10.1021/jf0525232"
SYNERGY = "https://doi.org/10.1093/chemse/bjaf043"
INTENSITY = "https://doi.org/10.1111/j.1365-2621.1971.tb15541.x"
DERIVATIVES = "https://doi.org/10.1271/bbb1961.32.797"
MORELID = "https://doi.org/10.1021/jf050056i"
S807 = "https://pmc.ncbi.nlm.nih.gov/articles/PMC5616206/ | https://patents.google.com/patent/WO2006084246A1/en"
GMP = "https://doi.org/10.1021/acs.jafc.4c03485"
PRIMARY_TASTE = {
    "2940": ("Umami enhancer", "Human sensory glutamate mixture, reduced detection threshold and increased umami intensity; standalone quality unresolved here.", SYNERGY),
    "2958": ("Direct umami tastant", "Sensory MSG evidence for corresponding glutamate parent; salt-specific intensity and additional enhancement depend on formulation.", INTENSITY),
    "2959": ("Both", "Human glutamate-mixture enhancement and direct taste reported for the disodium GMP form; representative row is calcium salt.", GMP + " | " + SYNERGY),
    "2960": ("Both", "Primary sensory results report a standalone umami threshold for IMP and enhancement with glutamate. Representative database row is calcium salt; assay conditions and salt forms can differ.", SYNERGY + " | " + GMP),
    "2933": ("Direct umami tastant", "Aqueous sensory test reported umami-like and slightly sour taste at 6.0 mmol/L; quality explicitly qualified.", MORELID),
    "3060": ("Umami enhancer", "Human sensory increase of sodium L-glutamate umami in green-tea study; standalone classification not inferred.", TEA),
    "3072": ("Direct umami tastant", "Sensory alpha-amino-acid data including L-aspartate and standalone taste described in primary study.", INTENSITY + " | https://www.jstage.jst.go.jp/article/nogeikagaku1924/65/2/65_2_163/_article/-char/en"),
    "3071": ("Umami enhancer", "IMP mixture synergy documented for sodium DL-threo-beta-hydroxyglutamate; formulation recorded.", "https://www.jstage.jst.go.jp/article/nogeikagaku1924/65/2/65_2_163/_article/-char/en"),
    "3131": ("Umami enhancer", "Human sensory increase of sodium L-glutamate umami in green-tea study; standalone classification not inferred.", TEA),
}
for compound in ("2983", "2984", "2988", "2990", "3001", "3002"):
    PRIMARY_TASTE[compound] = ("Umami enhancer", "Exact substitution and disodium nucleotide verified in the primary MSG synergism study.", DERIVATIVES)

for compound in ("2989","3000"):
    PRIMARY_TASTE[compound] = ("Umami enhancer", "Exact modified inosinate/purine riboside was measured with MSG in Table 4.", INTENSITY)
PRIMARY_TASTE["3086"] = ("Umami enhancer", "Sensory-guided yeast study confirmed N2-carboxyethyl-GMP enhancement. Model omits the stereo arrangements evaluated.", "https://doi.org/10.1021/jf102899j")
PRIMARY_TASTE["3083"] = ("Umami-related annotation, not further specified", "The exact S807 compound has receptor activation/potentiation data and verified CAS; standalone versus mixture human sensory evidence for this record remains unresolved.", S807)
PRIMARY_TASTE["3089"] = ("Umami-related annotation, not further specified", "The exact S336 oxalamide is reported as a synthetic hTAS1R1/TAS1R3 agonist; standalone versus mixture human sensory conditions remain unresolved.", "https://pmc.ncbi.nlm.nih.gov/articles/PMC5616206/")
EXTERNAL_CAS = {"3083":"745047-51-2","3089":"745047-53-4"}
PRIMARY_TASTE["3088"] = ("Umami enhancer", "Human paired-choice MSG potentiation in a study of N2-thiomethylated GMP derivatives; propyl derivative independently identified in subsequent literature.", "https://pubmed.ncbi.nlm.nih.gov/25375264/ | https://pmc.ncbi.nlm.nih.gov/articles/PMC11212044/")


def purine_kind(m, base, n9):
    base_rings = [set(ring) for ring in m.GetRingInfo().AtomRings() if set(ring) <= base]
    five = next(ring for ring in base_rings if len(ring)==5 and n9 in ring)
    six = next(ring for ring in base_rings if len(ring)==6)
    c4 = next(i for i in five & six if m.GetBondBetweenAtoms(n9, i))
    c5 = next(iter((five & six)-{c4}))
    c6 = next(i for i in six-five if m.GetBondBetweenAtoms(c5,i))
    c2 = next(i for i in six-five if m.GetAtomWithIdx(i).GetAtomicNum()==6 and
              sum(a.GetAtomicNum()==7 and a.GetIdx() in six for a in m.GetAtomWithIdx(i).GetNeighbors())==2)
    groups = []
    for i in (c2,c6):
        external = [a for a in m.GetAtomWithIdx(i).GetNeighbors() if a.GetIdx() not in base]
        group = [
            "O-alkyl" if a.GetAtomicNum()==8 and a.GetDegree()>1 else
            "oxo/hydroxy" if a.GetAtomicNum()==8 else a.GetSymbol()
            for a in external
        ]
        groups.append("+".join(sorted(group)) or "H")
    c2_group, c6_group = groups
    family = {"N":"adenine-like", "oxo/hydroxy":{"N":"guanine-like","oxo/hydroxy":"xanthine-like"}.get(c2_group,"hypoxanthine-like"),
              "S":"6-thiopurine","Cl":"6-chloropurine"}.get(c6_group,"other purine")
    return family, c2_group, c6_group


def partition(m):
    rings = [set(x) for x in m.GetRingInfo().AtomRings()]
    matches = []
    for sugar in rings:
        oxygens = [i for i in sugar if m.GetAtomWithIdx(i).GetAtomicNum() == 8]
        if len(sugar) != 5 or len(oxygens) != 1 or sum(m.GetAtomWithIdx(i).GetAtomicNum()==6 for i in sugar) != 4:
            continue
        ring_o = oxygens[0]
        for c1 in sugar - {ring_o}:
            if m.GetBondBetweenAtoms(c1, ring_o) is None:
                continue
            for attached in m.GetAtomWithIdx(c1).GetNeighbors():
                n = attached.GetIdx()
                if attached.GetAtomicNum() != 7 or n in sugar:
                    continue
                initial = [r for r in rings if n in r and len(r) in (5,6) and sum(m.GetAtomWithIdx(i).GetAtomicNum()==7 for i in r) >= 2]
                for base_ring in initial:
                    fused = [r for r in rings if len(r)==6 and len(r & base_ring)==2
                             and sum(m.GetAtomWithIdx(i).GetAtomicNum()==7 for i in r) >= 2]
                    base = base_ring | set().union(*fused)
                    family = "purine" if len(base)==9 else "pyrimidine" if len(base)==6 else None
                    if family is None or base & sugar:
                        continue
                    cut = Chem.RWMol(m)
                    cut.RemoveBond(c1, n)
                    frag = next(set(f) for f in Chem.GetMolFrags(cut) if n in f)
                    if c1 not in frag:
                        matches.append((family, sugar, ring_o, c1, base, frag, n))
    if not matches:
        return None
    family, sugar, ring_o, c1, base, base_fragment, n9 = sorted(matches, key=lambda x:(-len(x[4]), x[3]))[0]
    p = {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==15
         and any(b.GetBondType()==Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum()==8 for b in a.GetBonds())
         and sum(o.GetAtomicNum()==8 for o in a.GetNeighbors()) >= 3}
    attached_p = p - base_fragment
    phosphate = set(attached_p)
    for i in attached_p:
        for o in m.GetAtomWithIdx(i).GetNeighbors():
            if o.GetAtomicNum()==8 and all(a.GetAtomicNum()==15 for a in o.GetNeighbors()):
                phosphate.add(o.GetIdx())
    c4 = next(a.GetIdx() for a in m.GetAtomWithIdx(ring_o).GetNeighbors() if a.GetIdx()!=c1 and a.GetIdx() in sugar)
    c2 = next(a.GetIdx() for a in m.GetAtomWithIdx(c1).GetNeighbors() if a.GetIdx() in sugar and a.GetIdx()!=ring_o)
    c3 = next(i for i in sugar if i not in {ring_o,c1,c2,c4})
    carbons = {c2:"2'", c3:"3'", c4:"4'"}
    carbons.update({a.GetIdx():"5'" for a in m.GetAtomWithIdx(c4).GetNeighbors() if a.GetIdx() not in sugar and a.GetAtomicNum()==6})
    positions, linked = set(), set()
    for i in attached_p:
        for oxygen in m.GetAtomWithIdx(i).GetNeighbors():
            if oxygen.GetAtomicNum()!=8:
                continue
            for a in oxygen.GetNeighbors():
                if a.GetIdx() in carbons:
                    positions.add(carbons[a.GetIdx()])
                    linked.add(i)
    # A mono-, di-, or triphosphate count follows P-O-P links back to a sugar-bound phosphate.
    frontier = list(linked)
    while frontier:
        i = frontier.pop()
        for o in m.GetAtomWithIdx(i).GetNeighbors():
            if o.GetAtomicNum()==8:
                for a in o.GetNeighbors():
                    j = a.GetIdx()
                    if j in attached_p and j not in linked:
                        linked.add(j)
                        frontier.append(j)
    if attached_p - linked:
        phosphate = {i for i in phosphate if i in linked or any(a.GetIdx() in linked for a in m.GetAtomWithIdx(i).GetNeighbors())}
    all_atoms = set(range(m.GetNumAtoms()))
    sugar_fragment = all_atoms - base_fragment - phosphate
    reference = Chem.RWMol(m)
    for i in sorted(phosphate, reverse=True):
        reference.RemoveAtom(i)
    neutral = Chem.Mol(reference)
    Chem.SanitizeMol(neutral)
    parent = Chem.MolToSmiles(TAUTOMERS.Canonicalize(neutral))
    native = NATIVE_CANONICAL.get(parent, "")
    scaffold = Chem.MolFragmentToSmiles(m, sorted(base), canonical=True)
    substituents = base_fragment-base
    full_base = Chem.MolFragmentToSmiles(m, sorted(base_fragment), canonical=True)
    base_kind, c2, c6 = purine_kind(m, base, n9) if family=="purine" else ("pyrimidine", "", "")
    return dict(family=family, base_kind=base_kind, purine_c2_exocyclic=c2, purine_c6_exocyclic=c6, phosphate_count=len(linked), phosphate_position=";".join(sorted(positions)),
                native=native, base_fragment_smiles=full_base, base_ring_smiles=scaffold,
                n_candidate_partitions=len(matches), sugar_ring=sugar,
                regions={"phosphate":phosphate, "sugar":sugar_fragment,
                         "nucleobase_ring":base, "nucleobase_substituents":substituents})


def compound_class(source, structure, nucleotide):
    tags = sorted(k for k,p in COMPILED.items() if structure.HasSubstructMatch(p))
    if nucleotide:
        phosphorylated = nucleotide["phosphate_count"] > 0
        tags += [nucleotide["family"], "nucleotide" if phosphorylated else "nucleoside"]
        stage_class = ("Nucleotides" if nucleotide["native"] else "Nucleotide derivatives") if phosphorylated else "Nucleosides and related compounds"
        return stage_class, "Five-membered O ring C1 bonded to purine/pyrimidine N; sugar phosphate chain and unphosphorylated native parent checked by graph.", tags
    if source.ID in PRIMARY_OVERRIDES:
        group, evidence = PRIMARY_OVERRIDES[source.ID]
        return group, evidence, tags
    for tag, group in (("alpha_amino_acid_like", "Amino acids"), ("amide", "Amides"),
                       ("ester", "Esters"), ("glycoside_like", "Carbohydrates and derivatives"),
                       ("carboxylic_acid", "Organic acids")):
        if tag in tags:
            return group, MOTIFS[tag], tags
    return "Other compounds", "No preceding structural rule matched", tags


def stage1(out, data, nucleotide_by_id):
    mol, _, _, structures = data
    group_ig = pd.read_csv(core.FIXED / "epoch100_functional_group_molecule_ig.csv")
    cohort = mol[mol.label.eq(1)]
    records = []
    for row in cohort.itertuples():
        group, evidence, tags = compound_class(row, structures[row.dataset_id], nucleotide_by_id.get(row.dataset_id))
        role, taste_proof, source = PRIMARY_TASTE.get(
            row.ID, ("Unknown", "ChemTastesDB label confirmed. Verify an exact compound in standalone or mixture human sensory tests.", ""))
        records.append(dict(dataset_id=row.dataset_id, compound_id=row.ID, compound_name=row.Name,
                            original_smiles=row.original_SMILES, standardized_smiles=row.smiles,
                            source_cas=mol.loc[row.dataset_id,"CAS number"], source_pubchem=mol.loc[row.dataset_id,"PubChem CID"],
                            external_verified_cas=EXTERNAL_CAS.get(row.ID,""),
                            chemical_class=group, structural_tags=";".join(tags), chemical_class_evidence=evidence,
                            taste_annotation=row.Taste, tastant_enhancer_class=role, classification_evidence=taste_proof,
                            literature_reference=source, database_reference=row.Reference, merged_source_ids=row.merged_IDs,
                            merged_database_references=row.merged_References,
                            bemis_murcko_scaffold=row.murcko_scaffold, cv_fold=row.fold, oof_probability=row.input_probability,
                            prediction_correct=row.correct, total_signed_ig=row.ig_total, total_absolute_ig=row.total_abs_ig))
    inventory = pd.DataFrame(records).sort_values("compound_id")
    joined = group_ig[group_ig.is_umami_positive.eq(1)]
    for metric, prefix in (("signed_ig_sum","signed_ig"), ("abs_ig_sum","absolute_ig")):
        pivot = joined.pivot(index="dataset_id", columns="functional_group", values=metric).add_prefix(prefix + "_")
        inventory = inventory.merge(pivot, on="dataset_id", validate="one_to_one")
    summary = inventory.groupby("chemical_class", as_index=False).agg(
        n_compounds=("compound_id","size"), n_correct=("prediction_correct","sum"),
        median_probability=("oof_probability","median"), median_total_signed_ig=("total_signed_ig","median"),
        median_total_absolute_ig=("total_absolute_ig","median")).sort_values("n_compounds", ascending=False)
    summary["fraction_of_74"] = summary.n_compounds / len(inventory)
    ann_fields = ["compound_id","compound_name","taste_annotation","tastant_enhancer_class","classification_evidence",
                  "literature_reference","database_reference","merged_source_ids","merged_database_references"]
    ann = inventory[ann_fields].copy()
    queue = inventory[inventory.tastant_enhancer_class.isin(["Unknown","Umami-related annotation, not further specified"]) | inventory.compound_id.isin(["2940","2958","2959","2960","3060","3131"])]
    queue = queue[ann_fields + ["original_smiles","standardized_smiles","chemical_class","structural_tags","source_cas","source_pubchem","external_verified_cas"]].copy()
    queue["priority"] = np.where(queue.structural_tags.str.contains("menthyl|amide")|queue.compound_id.isin(["2940","2959","2960","3131"]), "high","routine")
    queue["verification_task"] = "Check exact salt/isomer, standalone taste, glutamate-mixture test, concentration and panel."
    raw = pd.read_excel(core.ROOT / "data/raw/ChemTastesDB_database.xlsx", dtype={"ID":str})
    gallic = raw[raw.Name.str.fullmatch("Gallic acid", case=False, na=False)]
    for row in gallic.to_dict("records"):
        gallic_key = core.canonical(row["canonical SMILES"])
        present = mol[mol.smiles.eq(gallic_key)]
        note = "Excluded from fixed primary dataset" if present.empty else "Present in fixed primary dataset"
        queue = pd.concat([queue, pd.DataFrame([dict(compound_id=row["ID"], compound_name=row["Name"], taste_annotation=row["Taste"],
            tastant_enhancer_class="Umami enhancer", classification_evidence="Glutamate-mixture sensory evidence. " + note,
            database_reference=row["Reference_(cod)/[pp]"], literature_reference=TEA, original_smiles=row["canonical SMILES"],
            standardized_smiles=gallic_key, priority="reference", verification_task="Track eligibility separately from the gallic acid ethyl ester.")])],ignore_index=True)
    for name, frame in (("umami_compound_inventory",inventory),("chemical_class_summary",summary),
                        ("tastant_enhancer_annotation",ann),("literature_verification_queue",queue)):
        core.save(out, f"01_{name}.csv", frame)
    return inventory, summary, ann, queue


def stage4(out, data, memberships):
    mol, atoms, old, _ = data
    atom_by_id = {i:g.set_index("atom_index") for i,g in atoms.groupby("dataset_id")}
    old_by_id = {i:g.set_index("atom_index") for i,g in old.groupby("dataset_id")}
    inventory, regions = [], []
    for key, info in memberships.items():
        source = mol.loc[key]
        n = info["phosphate_count"]
        region_index = info["regions"]
        if sorted(i for indices in region_index.values() for i in indices) != list(range(source.n_atoms)):
            raise ValueError(f"Nucleotide partition not exhaustive at {key}")
        record = dict(dataset_id=key, compound_id=source.ID, name=source.Name, smiles=source.smiles, label=source.label,
                      fold=source.fold, scaffold=source.murcko_scaffold, oof_probability=source.input_probability,
                      prediction_correct=source.correct, total_signed_ig=source.ig_total, total_absolute_ig=source.total_abs_ig,
                      subclass=f"{info['family']} " + ("nucleotide" if n else "nucleoside"),
                      modified=not bool(info["native"]), dominant_scaffold=source.murcko_scaffold==DOMINANT)
        record.update({k:v for k,v in info.items() if k not in ("regions","sugar_ring")})
        record["sugar_ring_indices"] = core.txt(info["sugar_ring"])
        inventory.append(record)
        for name, indices in region_index.items():
            new_stats = core.split_ig(atom_by_id[key], indices, source.total_abs_ig)
            old_stats = core.split_ig(old_by_id[key], indices, source.total_abs_ig_old)
            regions.append(dict(**record, region=name, atom_indices=core.txt(indices), **new_stats,
                                 **{f"{k}_old":v for k,v in old_stats.items()}))
    inv, reg = pd.DataFrame(inventory), pd.DataFrame(regions)
    summary = []
    for variable in ("subclass","family","phosphate_count","phosphate_position","modified","base_kind","base_fragment_smiles","native"):
        for (value,label,region), part in reg.groupby([variable,"label","region"], dropna=False):
            summary.append(dict(stratifier=variable, value=value, label=label, region=region, n_molecules=len(part),
                                n_with_region=int(part.n_atoms.gt(0).sum()),
                                median_signed=part.signed_sum.median(), median_abs=part.absolute_sum.median(),
                                median_normalized=part.normalized_signed.median(), median_abs_fraction=part.absolute_fraction.median(),
                                min_signed=part.signed_sum.min(), max_signed=part.signed_sum.max()))
    sensitivity = []
    for sample, frame in (("full_fixed_oof",mol),("exclude_dominant_scaffold",mol[mol.murcko_scaffold.ne(DOMINANT)]),
                          ("dominant_scaffold_only",mol[mol.murcko_scaffold.eq(DOMINANT)])):
        for nucleotide, group in frame.groupby(frame.dataset_id.isin(inv.dataset_id)):
            for label, group_by_label in group.groupby("label"):
                v = reg[reg.dataset_id.isin(group_by_label.dataset_id) & reg.region.eq("phosphate") & reg.n_atoms.gt(0)]
                sensitivity.append(dict(subset=sample, nucleotide_family=nucleotide, label=label, n=len(group_by_label),
                    folds=core.txt(group_by_label.fold.unique()), median_probability=group_by_label.input_probability.median(),
                    median_total_signed=group_by_label.ig_total.median(), median_total_absolute=group_by_label.total_abs_ig.median(),
                    n_sugar_phosphate=len(v), median_phosphate_signed=v.signed_sum.median(),
                    median_phosphate_normalized=v.normalized_signed.median()))
    for name, frame in (("compound_inventory",inv),("region_ig",reg),("subclass_summary",pd.DataFrame(summary)),
                        ("scaffold_sensitivity",pd.DataFrame(sensitivity))):
        core.save(out, f"04_nucleotide_{name}.csv", frame)
    return inv, reg, pd.DataFrame(sensitivity)
