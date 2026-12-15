#!/usr/bin/env python3
"""Annotate the 31 fixed mappings, chemical regions, and discordant pairs."""
from importlib import import_module

import numpy as np
import pandas as pd
from rdkit import Chem

core = import_module("24_revision_carboxyl_context")
nucleotides = import_module("25_revision_compounds_nucleotides")
CHEMISTRY = {
    1: ("Phosphorylation", "Adenosine 5'-OH esterified to phosphate."),
    2: ("Carboxylic acid / amide substitution", "Glutamate side-chain carboxyl replaces glutamine carboxamide; salt and named D/L also differ."),
    3: ("Carboxylic acid / amide substitution", "Aspartate side-chain carboxyl replaces asparagine carboxamide; named L/D also differs."),
    4: ("Carboxylation", "Aminoadipate terminal C is a side-chain carboxyl rather than methyl; common alpha-amino carboxyl retained."),
    5: ("Multiple structural changes", "Aminoadipate terminal carboxyl versus lysine terminal amine; side-chain heavy-atom map and named L/D differ."),
    6: ("Carboxylation", "Glutamate terminal carboxyl instead of norvaline terminal methyl; named L/D also differs."),
    7: ("Multiple structural changes", "Aminoadipate has a longer side-chain methylene chain and carboxyl where D-glutamine has an amide."),
    8: ("Side-chain modification", "Hydroxyphenethyl succinamide lacks the additional amine present in its comparator."),
    9: ("Multiple structural changes", "Aspartate side-chain carboxymethyl versus serine hydroxymethyl, plus named L/D difference."),
    10: ("Multiple structural changes", "Aspartate side-chain carboxyl replaces leucine's branched alkyl side chain."),
    11: ("Multiple structural changes", "Galloyl ester versus caffeoyl ester; phenolic hydroxylation differs and caffeoyl adds a two-carbon unsaturated spacer."),
    12: ("Side-chain modification", "Theanine N-ethylamide side chain versus norvaline alkyl chain; named L/D differs."),
    13: ("Multiple structural changes", "Hydroxyphenethyl erythronamide has a hydroxylated short chain; comparator has an amino-carboxylated chain."),
    14: ("Multiple structural changes", "Phenethyl hydroxypentanamide versus a quaternary ammonium-linked amide with an additional benzyl group."),
    15: ("Carboxylation", "Aspartate terminal carboxyl versus aminobutyrate terminal methyl; named L/D differs."),
    16: ("Multiple structural changes", "Menthyl carbamate with an ethyl-ester-bearing chain versus menthyl isovalerate, with no carbamate N."),
    17: ("Multiple structural changes", "Glutamate side chain is shorter and terminally carboxylated relative to norleucine."),
    18: ("Multiple structural changes", "Glutamate has a shorter side chain with terminal carboxyl, lysine a longer chain with terminal amino group."),
    19: ("Multiple structural changes", "Aminoadipate extends and carboxylates the alkyl side chain relative to norvaline."),
    20: ("Side-chain modification", "Homocysteinate has terminal sulfonic acid; norvaline has a terminal alkyl carbon and no sulfur."),
    21: ("Amide modification", "Theanine side-chain N-ethylamide versus glutamine primary amide; named L/D differs."),
    22: ("Multiple structural changes", "Morelid glucose–malate glycoside with two carboxyls versus trehalose with two glucose rings."),
    23: ("Multiple structural changes", "Hydroxyphenethyl gluconamide has an extended polyhydroxy chain; comparator has an amino-carboxylated chain."),
    24: ("Multiple structural changes", "5'-ribose phosphate plus purine C6 chlorine instead of adenine exocyclic amine."),
    25: ("Multiple structural changes", "5'-ribose phosphate plus purine C6 sulfur substitution instead of adenine exocyclic amine."),
    26: ("Carboxylic acid / amide substitution", "Same benzodioxole ring; N-heptan-4-yl carboxamide versus free acid."),
    27: ("Multiple structural changes", "Theanine N-ethylamide versus norleucine straight alkyl chain; terminal group and connectivity differ."),
    28: ("Multiple structural changes", "Glutamate has a side-chain carboxyl; methionine has a thioether and methyl terminus."),
    29: ("Multiple structural changes", "Homocysteinate side-chain sulfonic acid versus glutamine primary carboxamide."),
    30: ("Multiple structural changes", "Aspartate side-chain carboxyl versus cystine's symmetric disulfide with two amino-acid termini."),
    31: ("Multiple structural changes", "Glutamate carboxyethyl side chain versus serine hydroxymethyl side chain."),
}
FOCUS = {
    "A AMP / Adenosine":[1], "B 酸性アミノ酸関連":[2,3,4,5,6,7,17,18,19],
    "C Theogallin / 5-O-caffeoylquinic acid":[11], "D 合成エステル・アミド":[8,13,14,16,23,26],
    "E ヌクレオチド誘導体":[24,25],
}
COUNTER = [20,22,29,30]
STRUCTURE_NOTES = {
    "3070": "Monosodium DL-homocysteinate (source spelling DL-homocystate); original Na+ and sulfonate. D/L claim from name; SMILES encodes connectivity.",
    "2933": "(S)-Malic acid 1-O-D-glucopyranoside (morelid); connectivity agrees with the primary sensory study. The graph does not specify S or D.",
    "3072": "Monosodium L-aspartate (database name); model parent is aspartic acid with unspecified stereochemistry.",
    "3551": "Cystine (disulfide dimer); database names the D form, configuration unspecified in SMILES.",
    "0822": "Glutamine connectivity; database name D-Glutamine, model SMILES lacks stereochemistry.",
    "0840": "2-Aminopentanoic acid (norvaline); D form from name, stereochemistry unspecified in graph.",
    "1291": "Trehalose connectivity (two glucosyl residues joined through an anomeric O); configurational identity from name.",
}
THEOGALLIN = {
    "galloyl_related": "[O,N]-[CX3](=O)-c1cc([OX2H])c([OX2H])c([OX2H])c1",
    "caffeoyl_related": "[O,N]-[CX3](=O)-[CX3]=[CX3]-c1ccc([OX2H])c([OX2H])c1",
    "quinic_acid_related": "[C;R]1([O])([CX3](=O)[O])C[C]([O])[C]([O])[C]([O])C1",
    "quinic_lactone_related": "[C;R]1([OX2H])([CX3;R](=O)[O;R])CCCCC1",
}
CHEM_TAGS = {**nucleotides.MOTIFS, **THEOGALLIN, **core.OTHER_ACIDS,
             "alkene": "[C;!a]=[C;!a]", "disulfide": "[#6]-S-S-[#6]",
             "aryl_chloride": "c-Cl", "aromatic_exocyclic_sulfur": "c~[S;!a]",
             "hydroxyl": "[OX2H]-[#6;!$([CX3]=O)]",
             "amine": core.AMINE, "sugar_OH": "[C;R]-[OX2H]"}


def frag(m, indices):
    return Chem.MolFragmentToSmiles(m, atomsToUse=list(sorted(indices))) if indices else ""


def boundary(m, common, unique):
    return ";".join(f"{edge.GetBeginAtomIdx()}-{edge.GetEndAtomIdx()}:{edge.GetBondType()}"
                    for edge in m.GetBonds()
                    if (edge.GetBeginAtomIdx() in common and edge.GetEndAtomIdx() in unique)
                    or (edge.GetEndAtomIdx() in common and edge.GetBeginAtomIdx() in unique))


def stereo(m):
    return sum(item.specified == Chem.StereoSpecified.Specified for item in Chem.FindPotentialStereo(m))


def pair_role_regions(m, by_region, tags):
    atoms = set(range(m.GetNumAtoms()))
    if by_region is not None:
        return by_region["regions"]
    ester = set().union(*(set(match[:3]) for match in m.GetSubstructMatches(core.query("[CX3](=[OX1])[OX2][#6]"))))
    arylacyl_ester = {
        idx for idx in ester
        if any(m.HasSubstructMatch(core.query(s)) for s in THEOGALLIN.values())
    }
    if not (tags["quinic_acid_related"] and arylacyl_ester
            and (tags["galloyl_related"] or tags["caffeoyl_related"])):
        return {}
    # Pair 11 members have one ester. Sever the acyl-carbon / ester-oxygen bond and allocate each side.
    if len(arylacyl_ester) != 3:
        return {}
    acyl = next(i for i in arylacyl_ester if m.GetAtomWithIdx(i).GetAtomicNum()==6)
    bridge_o = next(o.GetIdx() for o in m.GetAtomWithIdx(acyl).GetNeighbors()
                    if o.GetIdx() in arylacyl_ester and m.GetBondBetweenAtoms(acyl,o.GetIdx()).GetBondType()==Chem.BondType.SINGLE)
    cut = Chem.RWMol(m)
    cut.RemoveBond(acyl, bridge_o)
    acid_side = next(set(x) for x in Chem.GetMolFrags(cut) if acyl in x)
    phenols = {i for i in acid_side if m.GetAtomWithIdx(i).GetAtomicNum()==8
               and m.GetAtomWithIdx(i).GetTotalNumHs()>0 and any(a.GetIsAromatic() for a in m.GetAtomWithIdx(i).GetNeighbors())}
    aromatic = {i for i in acid_side if m.GetAtomWithIdx(i).GetIsAromatic()}
    spacer = acid_side - arylacyl_ester - aromatic - phenols
    quinic = atoms - acid_side - arylacyl_ester
    return dict(quinic_acid=quinic, ester_linkage=arylacyl_ester, aromatic_hydroxyl=phenols,
                aromatic_ring=aromatic, caffeoyl_unsaturated_spacer=spacer)


def region_row(pair_id, role, m, atoms, old, n_total, n_total_old, label, indices):
    return dict(pair_id=pair_id, pair_role=role, region=label, atom_indices=core.txt(indices),
                region_smiles=frag(m, indices), **core.split_ig(atoms, indices, n_total),
                **{f"{k}_old":v for k,v in core.split_ig(old, indices, n_total_old).items()})


def stage3_and_5(out, data, nucleotide_by_id):
    mol, atoms, old_atoms, structures = data
    mol_key = mol.set_index("smiles").dataset_id
    new_by_id = {key:g.set_index("atom_index") for key,g in atoms.groupby("dataset_id")}
    old_by_id = {key:g.set_index("atom_index") for key,g in old_atoms.groupby("dataset_id")}
    input_pairs = pd.read_csv(core.ROOT / "data/ig/matched_pairs/matched_pair_ig_summary.csv",
                              keep_default_na=False, dtype={"positive_id":str,"negative_id":str}).set_index("pair_id")
    comparisons = pd.read_csv(core.FIXED / "matched_pair_comparison.csv").set_index("pair_id")
    tag_patterns = {k:core.query(v) for k,v in CHEM_TAGS.items()}
    tags_by_id = {i:{name:{a for hit in m.GetSubstructMatches(q) for a in hit}
                     for name,q in tag_patterns.items()} for i,m in structures.items()}
    rows, atom_rows, region_rows, queue, related = [], [], [], [], []
    for pair_id, pair in input_pairs.iterrows():
        query = core.query(pair.mcs_smarts)
        category, change = CHEMISTRY[pair_id]
        pair_record = comparisons.loc[pair_id].to_dict()
        pair_record.update(pair_id=pair_id, transformation_category=category, chemical_difference=change,
                           multiple_changes=category=="Multiple structural changes", graph_encodes_stereochemistry=False)
        record_roles = {}
        for role, origin in (("umami","positive"),("nonumami","negative")):
            key = mol_key[pair[f"{role}_smiles"]]
            source, m = mol.loc[key], structures[key]
            new, old = new_by_id[key], old_by_id[key]
            tag_sets = tags_by_id[key]
            total, prev_total = source.total_abs_ig, source.total_abs_ig_old
            common = core.idx(pair[f"{role}_common_atom_indices"])
            specific = set(core.idx(pair[f"{role}_specific_atom_indices"]))
            matches = m.GetSubstructMatches(query, uniquify=False, maxMatches=4096)
            if common not in matches or specific != set(range(m.GetNumAtoms()))-set(common) or source.ID != pair[f"{origin}_id"]:
                raise ValueError(f"Archived mapping no longer matches Pair {pair_id}, {role}")
            candidate_sets = {frozenset(range(m.GetNumAtoms()))-set(x) for x in matches}
            nn = [new.loc[sorted(c)].signed_ig.sum() for c in candidate_sets]
            oo = [old.loc[sorted(c)].signed_ig.sum() for c in candidate_sets]
            regions = pair_role_regions(m, nucleotide_by_id.get(key), tag_sets)
            if regions and sorted(a for v in regions.values() for a in v) != list(range(m.GetNumAtoms())):
                raise ValueError(f"Pair {pair_id}, {role} region partition is incomplete")
            assigned = {a:name for name, ids in regions.items() for a in ids}
            for name, indices in regions.items():
                region_rows.append(region_row(pair_id, role, m, new, old, total, prev_total, name, indices))
                region_rows.append(region_row(pair_id, role, m, new, old, total, prev_total, name+"__specific", indices & specific))
            if pair_id == 11:
                name = "galloyl" if role=="umami" else "caffeoyl"
                ids = set().union(*(regions[k] for k in ("aromatic_ring","aromatic_hydroxyl","ester_linkage","caffeoyl_unsaturated_spacer")))
                region_rows.append(region_row(pair_id, role, m, new, old, total, prev_total, name+"__acyl_atoms_with_bridge_o", ids))
                # Carbonyl C and O are part of the acyl group. The ester bridge oxygen belongs to the quinic alcohol.
                acyl = {i for i in ids if not (i in regions["ester_linkage"] and m.GetAtomWithIdx(i).GetAtomicNum()==8
                        and all(b.GetBondType()==Chem.BondType.SINGLE for b in m.GetAtomWithIdx(i).GetBonds()))}
                region_rows.append(region_row(pair_id, role, m, new, old, total, prev_total, name+"__acyl_only", acyl))
                region_rows.append(region_row(pair_id, role, m, new, old, total, prev_total, "quinic_acid__including_ester_bridge", set(range(m.GetNumAtoms()))-acyl))
            for tag, indices in tag_sets.items():
                if indices & specific:
                    region_rows.append(region_row(pair_id, role, m, new, old, total, prev_total,
                                                  "tag_specific__"+tag, indices & specific))
            values = dict(dataset_id=key, compound_id=source.ID, model_smiles=source.smiles,
                          database_name=source.Name, original_smiles=source.original_SMILES,
                          database_taste=source.Taste, label=source.label, reference=source.Reference,
                          cas=source["CAS number"], pubchem_cid=source["PubChem CID"],
                          standardized_stereo_count=stereo(m), source_stereo_count=stereo(Chem.MolFromSmiles(source.original_SMILES)),
                          correctness_epoch100=source.correct, correctness_archived=source.correct_old,
                          specific_substructure=frag(m,specific), mcs_attachment_bonds=boundary(m,set(common),specific),
                          common_order=";".join(map(str,common)), specific_indices=core.txt(specific),
                          equivalent_ordered_maps=len(matches), distinct_specific_sets=len(candidate_sets), map_count_is_capped=len(matches)==4096,
                          mcs_alt_epoch100_min=min(nn), mcs_alt_epoch100_max=max(nn),
                          mcs_alt_archived_min=min(oo), mcs_alt_archived_max=max(oo))
            pair_record.update({f"{role}_{name}":value for name,value in values.items()})
            record_roles[role] = (key,common,assigned,tag_sets)
            if pair_id in set(sum(FOCUS.values(),[])) | set(COUNTER) or pair_record["specific_signed_direction_changed"]:
                role_lit = nucleotides.PRIMARY_TASTE.get(source.ID, ("Unknown","","")) if role == "umami" else ("Unknown","","")
                queue.append(dict(pair_id=pair_id, role=role, compound_id=source.ID, name=source.Name,
                                  original_smiles=source.original_SMILES, standardized_smiles=source.smiles,
                                  source_taste=source.Taste, cas=source["CAS number"], pubchem_cid=source["PubChem CID"],
                                  database_reference=source.Reference, verified_role=role_lit[0], verified_reference=role_lit[2],
                                  verified_external_cas=nucleotides.EXTERNAL_CAS.get(source.ID,""),
                                  task="Verify exact structure/tautomer and formulation and retrieve sensory assay conditions."))
        u_key,u_map,u_assigned,u_tags=record_roles["umami"]
        n_key,n_map,n_assigned,n_tags=record_roles["nonumami"]
        pair_record["named_stereochemical_context"] = (
            "Explicit source names indicate stereo labels in the acid-amino or glycoside series; see names/original SMILES."
            if any(token in (pair.positive_name+" "+pair.negative_name) for token in ("D-","L-","DL-","(S)","(R)","threo","erythro"))
            else "Model graph does not specify stereochemistry; names and original records retained."
        )
        for name in ("archived","epoch100"):
            pair_record[f"{name}_delta_signed_normalized"] = (
                pair_record[f"umami_specific_signed_fraction_of_total_abs_{name}"]
                - pair_record[f"nonumami_specific_signed_fraction_of_total_abs_{name}"]
            )
            pair_record[f"{name}_delta_map_min"] = pair_record[f"umami_mcs_alt_{name}_min"] - pair_record[f"nonumami_mcs_alt_{name}_max"]
            pair_record[f"{name}_delta_map_max"] = pair_record[f"umami_mcs_alt_{name}_max"] - pair_record[f"nonumami_mcs_alt_{name}_min"]
        for role, key, matched, others, assigned, tag_sets in (
            ("umami",u_key,u_map,n_map,u_assigned,u_tags), ("nonumami",n_key,n_map,u_map,n_assigned,n_tags)
        ):
            other_key = n_key if role=="umami" else u_key
            mapping = {a:(index,b) for index,(a,b) in enumerate(zip(matched,others))}
            for atom in structures[key].GetAtoms():
                i = atom.GetIdx()
                mcs_index, paired_index = mapping.get(i,(np.nan,np.nan))
                rec = dict(pair_id=pair_id, pair_role=role, dataset_id=key, atom_index=i, atom_symbol=atom.GetSymbol(),
                           mcs_region="common" if i in mapping else "specific", mcs_query_index=mcs_index,
                           counterpart_atom_index=paired_index, chemistry_region=assigned.get(i,""),
                           functional_tags=";".join(k for k,v in tag_sets.items() if i in v))
                for label, values in (("epoch100",new_by_id),("archived",old_by_id)):
                    rec[f"signed_ig_{label}"] = val = values[key].loc[i,"signed_ig"]
                    rec[f"absolute_ig_{label}"] = values[key].loc[i,"abs_ig"]
                    rec[f"signed_minus_counterpart_{label}"] = val-values[other_key].loc[int(paired_index),"signed_ig"] if i in mapping else np.nan
                atom_rows.append(rec)
        rows.append(pair_record)
    annotate = pd.DataFrame(rows).sort_values("pair_id")
    if len(annotate)!=31 or int(annotate.specific_signed_direction_changed.sum())!=10:
        raise ValueError("Fixed pair coverage or sign transitions differ from the audited comparison")
    for key, tags in tags_by_id.items():
        if any(tags[name] for name in THEOGALLIN):
            row = mol.loc[key]
            related.append(dict(dataset_id=key, compound_id=row.ID, name=row.Name, smiles=row.smiles,
                                label=row.label, database_taste=row.Taste, fold=row.fold, oof_probability=row.input_probability,
                                reference=row.Reference,
                                **{name:core.txt(tags[name]) for name in THEOGALLIN},
                                **{f"{name}_signed_ig":new_by_id[key].loc[sorted(tags[name]),"signed_ig"].sum()
                                   if tags[name] else np.nan for name in THEOGALLIN}))
    transformed = []
    for category, subset in annotate.groupby("transformation_category"):
        for variant in ("archived","epoch100"):
            delta = subset[f"specific_signed_difference_{variant}"]
            transformed.append(dict(transformation_category=category, checkpoint=variant,n_pairs=len(subset),
                                    n_umami_higher=int(delta.gt(0).sum()), n_equal=int(delta.eq(0).sum()),
                                    median_signed_difference=delta.median(),
                                    median_normalized_signed_difference=subset[f"{variant}_delta_signed_normalized"].median(),
                                    n_changed_direction=int(subset.specific_signed_direction_changed.sum())))
    discordant = annotate[annotate.pair_id.isin(COUNTER)].copy()
    for role in ("umami","nonumami"):
        cohort = []
        for row in discordant.itertuples():
            key = getattr(row,f"{role}_dataset_id")
            tags = tags_by_id[key]
            af = mol.loc[key].fold
            key_tag = "glycoside_like" if tags["glycoside_like"] else "alpha_amino_acid_like"
            others = mol[(mol.fold.ne(af)) & (mol.label.eq(1))]
            cohort.append(sum(bool(tags_by_id[i][key_tag]) for i in others.dataset_id))
        discordant[f"{role}_n_training_positives_with_related_structural_tag"] = cohort
        discordant[f"{role}_related_structural_tag"] = [
            "glycoside_like" if tags_by_id[key]["glycoside_like"] else "alpha_amino_acid_like"
            for key in discordant[f"{role}_dataset_id"]]
        discordant[f"{role}_identity_note"] = discordant[f"{role}_compound_id"].map(STRUCTURE_NOTES)
    discordant["causation_status"] = "See report. Observed score, scale, mapping and labels do not identify a causal explanation."
    for filename, frame in (
        ("03_pair_structural_annotation.csv",annotate),("03_pair_atom_level_ig.csv",pd.DataFrame(atom_rows)),
        ("03_pair_transformation_summary.csv",pd.DataFrame(transformed)),("03_theogallin_related_compounds.csv",pd.DataFrame(related)),
        ("03_pair_literature_verification_queue.csv",pd.DataFrame(queue)),
        ("03_pair_chemical_region_ig.csv",pd.DataFrame(region_rows)),("05_discordant_pairs_analysis.csv",discordant)
    ):
        core.save(out,filename,frame)
    return annotate, pd.DataFrame(region_rows), pd.DataFrame(related), discordant
