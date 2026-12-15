#!/usr/bin/env python3
"""Reproduce the frozen full-primary attribution analysis before extending it."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import scipy
from rdkit import Chem
from scipy.special import expit
from sklearn import __version__ as sklearn_version
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FG = "data/ig/functional_group_compare/"
IG = "data/ig/analysis/"
PAIRS = "data/ig/matched_pairs/"
KMOL = "data/kmol/full_primary/"
INPUTS = {
    "model_input": KMOL + "umami_full_primary.csv",
    "folds": KMOL + "scaffold_cv/scaffold_fold_assignments.csv",
    "splits": KMOL + "scaffold_cv/scaffold_5fold_splits.json",
    "dataset": "data/processed/umami_primary_dataset.csv",
    "training_set": "data/model_sets/training_full_primary.csv",
    "positive": "data/processed/umami_positive_final.csv",
    "negative": "data/processed/negative_primary_final.csv",
    "raw": "data/raw/ChemTastesDB_database.xlsx",
    "atom": IG + "oof_atom_ig_master.csv",
    "molecule": IG + "oof_molecule_ig_master.csv",
    "groups": FG + "functional_group_per_molecule_all.csv",
    "group_stats": FG + "functional_group_comparison.csv",
    "raw_pairs": "data/analysis/high_similarity_pairs_with_mcs.csv",
    "pairs": PAIRS + "matched_pair_ig_summary.csv",
    "pair_atoms": PAIRS + "matched_pair_atom_annotations.csv",
    "subsets": PAIRS + "sensitivity/matched_pair_sensitivity_subsets.csv",
    "pair_sensitivity": PAIRS + "sensitivity/matched_pair_sensitivity_results.csv",
    "checkpoints": "data/ig/full_primary_oof/best_fold_checkpoints.csv",
    "config": "configs/kmol/umami_full_primary_scaffold_cv_weighted.json",
    "class_weight": KMOL + "full_primary_class_weight.json",
    "cv_log": "data/logs/umami_full_primary_scaffold_cv/2026-10-03_09-51/log_2026-10-03_09-51.log",
}


def module(filename):
    spec = importlib.util.spec_from_file_location(filename, ROOT / "src" / filename)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def read(key, **kwargs):
    return pd.read_csv(ROOT / INPUTS[key], **kwargs)


def indices(value):
    return tuple(int(index) for index in str(value).split(";") if index)


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)


def write(out, name, content):
    with (out / name).open("x", encoding="utf-8") as stream:
        if isinstance(content, pd.DataFrame):
            content.to_csv(stream, index=False)
        else:
            stream.write(content)


def load():
    metadata = read("dataset", keep_default_na=False, dtype={"ID": str})
    metadata["smiles"] = metadata.ml_SMILES.map(canonical)
    mol = read("molecule").merge(metadata, on="smiles", validate="one_to_one", suffixes=("", "_source"))
    folds = read("folds", keep_default_na=False).set_index("row_id")
    mol["scaffold"] = mol.dataset_id.map(folds.murcko_scaffold)
    atoms = read("atom").sort_values(["dataset_id", "atom_index"])
    sums = atoms.groupby("dataset_id").agg(total_signed_ig=("signed_ig", "sum"), total_absolute_ig=("abs_ig", "sum"))
    mol = mol.join(sums, on="dataset_id").set_index("dataset_id", drop=False)
    mol["prediction_correct"] = (mol.input_probability.ge(0.5).astype(int) == mol.label)
    return mol, atoms, folds


def audit(out):
    checks = []

    def check(name, expected, observed, precision=None):
        compared = round(observed, precision) if precision is not None else observed
        checks.append(dict(check=name, expected=expected, observed=observed, pass_check=expected == compared))

    mol, atoms, folds = load()
    atom_groups = dict(tuple(atoms.groupby("dataset_id")))
    model_input = read("model_input")
    split = json.loads((ROOT / INPUTS["splits"]).read_text())
    cv = {int(i): int(key.split("_")[-1]) for key, members in split.items() for i in members}
    check("full_primary_compounds", 2394, len(model_input))
    check("umami", 74, int(model_input.umami.sum()))
    check("non_umami", 2320, int(model_input.umami.eq(0).sum()))
    check("ids_covered_in_all_sources", True, set(mol.index) == set(model_input.index) == set(folds.index) == set(cv) == set(atom_groups))
    check("unique_fold_memberships", 2394, sum(map(len, split.values())))
    check("one_fold_per_scaffold", 1, int(folds.groupby("murcko_scaffold").fold.nunique().max()))
    aligned = mol.sort_index()
    check("model_input_and_fold_smiles_match", True, bool(np.array_equal(aligned.smiles, model_input.smiles) and np.array_equal(aligned.smiles, folds.loc[aligned.index].smiles)))
    check("chemical_source_and_fold_labels_match", True, bool(np.array_equal(aligned.label, aligned.label_source) and np.array_equal(aligned.label, model_input.umami) and np.array_equal(aligned.label, folds.loc[aligned.index].umami)))
    check("frozen_fold_assignments_match", True, bool(np.array_equal(aligned.fold, folds.loc[aligned.index].fold) and all(cv[i] == r.fold for i, r in aligned.iterrows())))
    check("probability_matches_sigmoid_logit", True, bool(np.allclose(expit(aligned.input_logit), aligned.input_probability, atol=1e-7)))
    for metric, score, expected_mean, expected_halfwidth in (
        ("roc_auc", roc_auc_score, 0.9501, 0.0364),
        ("pr_auc", average_precision_score, 0.7221, 0.1965),
    ):
        values = [score(frame.label, frame.input_probability) for _, frame in mol.groupby("fold")]
        check(metric + "_fold_mean", expected_mean, np.mean(values), 4)
        check(metric + "_reported_halfwidth", expected_halfwidth, 1.96 * np.std(values) / np.sqrt(len(values)), 4)
    check("atom_signed_sums_match_molecule_ig", True, bool(np.allclose(aligned.total_signed_ig, aligned.ig_total, atol=1e-5)))
    check("canonical_smiles_atom_order", True, bool(atoms.smiles.eq(atoms.canonical_smiles).all() and mol.smiles.eq(mol.canonical_smiles).all()))

    existing = module("12_compare_functional_group_ig.py")
    patterns = existing.compile_patterns()
    recs = []
    atom_mismatches = feature_errors = 0
    for i, row in aligned.iterrows():
        rd_mol = Chem.MolFromSmiles(row.smiles)
        group = atom_groups[i]
        features = np.array([json.loads(value) for value in group.feature_ig_json])
        if features.shape != (row.n_atoms, 45) or not (
            np.allclose(features.sum(axis=1), group.signed_ig, atol=1e-6)
            and np.allclose(np.abs(features).sum(axis=1), group.abs_ig, atol=1e-6)
        ):
            feature_errors += 1
        fingerprint = [(a.GetAtomicNum(), a.GetFormalCharge(), int(a.GetIsAromatic())) for a in rd_mol.GetAtoms()]
        source = list(group[["atomic_number", "formal_charge", "is_aromatic"]].itertuples(index=False, name=None))
        if (fingerprint != source or list(group.atom_index) != list(range(row.n_atoms))
            or not group.smiles.eq(row.smiles).all() or not group.fold.eq(row.fold).all()
            or not group.label.eq(row.label).all() or not np.allclose(group.input_probability, row.input_probability)):
            atom_mismatches += 1
        memberships = {}
        all_matched = set()
        for label, pattern in patterns.items():
            matched = {a for hit in rd_mol.GetSubstructMatches(pattern) for a in hit}
            if matched:
                memberships[label] = matched
                all_matched.update(matched)
        unassigned = set(range(row.n_atoms)) - all_matched
        if unassigned:
            memberships["unassigned"] = unassigned
        group = group.set_index("atom_index")
        for label, members in memberships.items():
            values = group.loc[sorted(members)]
            recs.append(dict(dataset_id=i, functional_group=label, canonical_smiles=row.smiles,
                             is_umami_positive=int(row.label), signed_ig_sum=values.signed_ig.sum(), abs_ig_sum=values.abs_ig.sum()))
    check("rdkit_atom_metadata_and_ig_indices", 0, atom_mismatches)
    check("feature_ig_json_aggregates", 0, feature_errors)
    calculated = pd.DataFrame(recs)
    old = read("groups")
    joined = old.merge(calculated, on=["dataset_id", "functional_group"], suffixes=("_old", "_new"), validate="one_to_one")
    check("regenerated_functional_group_ig", True, bool(len(old) == len(calculated) == len(joined) and all(np.allclose(joined[c + "_old"], joined[c + "_new"]) for c in ("signed_ig_sum", "abs_ig_sum"))))
    acid = existing.ig_stats(calculated).set_index("functional_group").loc["carboxylic_acid"]
    check("carboxylic_acid_umami", 18, int(acid.n_umami_molecules))
    check("carboxylic_acid_non_umami", 544, int(acid.n_nonumami_molecules))
    check("carboxylic_acid_umami_signed_ig_median", 4.189, acid.umami_signed_median, 3)
    check("carboxylic_acid_non_umami_signed_ig_median", 1.462, acid.nonumami_signed_median, 3)
    check("carboxylic_acid_signed_ig_fdr_q", 0.034, acid.signed_mw_q, 3)
    pair_input = read("raw_pairs", keep_default_na=False, dtype={"positive_id": str, "negative_id": str})
    stored = read("pairs", keep_default_na=False, dtype={"positive_id": str, "negative_id": str}).set_index("pair_id")
    by_smiles = aligned.set_index("smiles")
    wins, bad_pairs, reversals = 0, [], []
    for pid, record in enumerate(pair_input.itertuples(index=False), start=1):
        query = Chem.MolFromSmarts(record.mcs_smarts)
        pair = stored.loc[pid]
        sums = []
        for prefix, input_role, role, expected_label in (("pos", "positive", "umami", 1), ("neg", "negative", "nonumami", 0)):
            smiles = getattr(record, input_role + "_smiles")
            id_ = getattr(record, input_role + "_id")
            row = by_smiles.loc[smiles]
            rd_mol = Chem.MolFromSmiles(smiles)
            common = indices(getattr(record, prefix + "_mcs_atom_indices"))
            specific = indices(getattr(record, prefix + "_specific_atom_indices"))
            if (common not in rd_mol.GetSubstructMatches(query, uniquify=False, maxMatches=10000)
                or set(specific) != set(range(row.n_atoms)) - set(common)
                or row.label != expected_label or row.ID != id_ or pair[input_role + "_id"] != id_
                or pair[role + "_smiles"] != smiles
                or indices(pair[role + "_common_atom_indices"]) != common
                or indices(pair[role + "_specific_atom_indices"]) != specific):
                bad_pairs.append((pid, role))
            value = atom_groups[row.dataset_id].set_index("atom_index").loc[list(specific), "signed_ig"].sum()
            if not np.isclose(value, pair[role + "_specific_signed_sum"]):
                bad_pairs.append((pid, role, "signed sum"))
            sums.append(value)
        wins += int(sums[0] > sums[1])
        if sums[0] < sums[1]:
            reversals.append(pid)
    check("frozen_pairs", 31, len(pair_input))
    check("pair_index_identity_and_recomputed_signed_ig", "[]", str(bad_pairs))
    check("higher_specific_signed_ig_in_umami", 27, wins)
    check("discordant_pair_ids", "[20, 22, 29, 30]", str(reversals))

    cv_config = json.loads((ROOT / INPUTS["config"]).read_text())
    cv_lines = (ROOT / INPUTS["cv_log"]).read_text().splitlines()
    selector = module("10_select_best_fold_checkpoints.py")
    restores = {fold: [] for fold in range(5)}
    for line_number, line in enumerate(cv_lines, 1):
        match = selector.PATTERN.search(line)
        if match:
            restores[int(match["fold"])].append((line_number, match["path"], int(match["epoch"])))
    manifest = dict(INPUTS)
    if (ROOT / "README").is_file():
        manifest["original_run_readme"] = "README"
    elif (ROOT / "README.md").is_file():
        manifest["repository_readme"] = "README.md"
    evidence = []
    for record in read("checkpoints").itertuples(index=False):
        fold = record.fold
        selected = record.selected_checkpoint
        relative = f"configs/kmol/ig_full_primary/ig_fold_{fold}.json"
        config = json.loads((ROOT / relative).read_text())
        actual = restores[fold]
        folder = Path(selected).parent
        final_exists = (ROOT / folder / f"checkpoint.{cv_config['epochs']}.pt").is_file()
        evidence.append((fold, record.selected_epoch, len(actual) - 1, record.selected_restore_line, final_exists))
        check(f"fold_{fold}_ig_checkpoint_matches_final_restore", True, bool(
            actual and actual[-1] == (record.selected_restore_line, selected, record.selected_epoch)
            and len(actual) == record.n_restore_events
            and (ROOT / selected).is_file()
            and config["checkpoint_path"] == selected and config["test_split"] == f"fold_{fold}"
        ))
        manifest[f"ig_config_{fold}"] = relative
        manifest[f"selected_checkpoint_{fold}"] = selected
        manifest[f"training_log_{fold}"] = folder / "logs.txt"
    kmol_source = ROOT.parent / "kmol/src/kmol"
    standard_cv = (kmol_source / "run.py").read_text().split("    def standard_cv(", 1)[1].split("    def _collect_predictions(", 1)[0]
    executors = (kmol_source / "model/executors.py").read_text()
    selection = executors.split("    def find_best_checkpoint(", 1)[1].split("    def get_network(", 1)[0]
    used_test_labels = (
        any("job_command='standard_cv'" in line for line in cv_lines)
        and "mode=CrossValidationStreamer.Mode.TEST" in standard_cv
        and "pipeliner.find_best_checkpoint(data_loader=test_loader)" in standard_cv
        and "pipeliner.predict(data_loader=test_loader)" in standard_cv
        and "self.evaluate_all(data_loader=data_loader)" in selection
        and "np.argmax" in selection and "self.config.target_metric" in selection
        and cv_config["target_metric"] == "pr_auc"
    )
    check("checkpoint_selection_independent_of_test_fold_labels", True, False if used_test_labels else "not verified")
    weights = json.loads((ROOT / INPUTS["class_weight"]).read_text())
    uses_all_counts = (weights["positive"] == 74 and weights["negative"] == 2320
                       and np.isclose(weights["pos_weight"], 2320 / 74)
                       and cv_config["criterion"]["pos_weight"] == weights["pos_weight"])
    check("training_class_weight_independent_of_test_fold_label_counts", True, False if uses_all_counts else "not verified")
    for k in range(5):
        for suffix in ("atom_ig", "molecule_ig_summary"):
            manifest[f"fold_{k}_{suffix}"] = f"data/ig/full_primary_oof_v2/fold_{k}_{suffix}.csv"
    for name in ("02_finalize_umami_dataset", "03_prepare_negative_dataset", "05_analyze_umami_negative_pairs",
                 "08_prepare_full_primary_input", "08_make_full_primary_scaffold_config", "10_select_best_fold_checkpoints",
                 "10_export_signed_ig_v2", "12_compare_functional_group_ig",
                 "13_analyze_matched_pairs_ig_v2", "17_matched_pair_sensitivity"):
        manifest[name] = f"src/{name}.py"
    for relative in ("run.py", "data/streamers.py", "data/featurizers.py", "model/executors.py", "model/metrics.py",
                     "core/helpers.py", "model/architectures/graph_convolutional_network.py",
                     "model/layers/layers.py"):
        path = ROOT.parent / "kmol/src/kmol" / relative
        if path.is_file():
            manifest[f"kmol_{relative}"] = path
    rows = []
    for key, relative in manifest.items():
        path = ROOT / relative
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                digest.update(chunk)
        rows.append(dict(role=key, path=str(relative), bytes=path.stat().st_size, sha256=digest.hexdigest()))
    write(out, "00_input_file_manifest.csv", pd.DataFrame(rows))
    write(out, "00_reproduction_check.csv", pd.DataFrame(checks))
    failures = [r["check"] for r in checks if not r["pass_check"]]
    changed = aligned[aligned.smiles.ne(aligned.ml_SMILES)]
    charge_changes = ", ".join(f"{r.Name} (ID {r.ID})" for r in changed.itertuples())
    stereo_specified = sum(any(s.specified == Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(Chem.MolFromSmiles(smiles))) for smiles in mol.smiles)
    smarts = "\n".join(f"- `{group}` — `{query}`" for group, query in existing.FUNCTIONAL_GROUP_SMARTS.items())
    epoch_table = "\n".join(
        f"| {fold} | {epoch} | {candidates} | {line} | {'あり' if final_exists else 'なし'} |"
        for fold, epoch, candidates, line, final_exists in evidence
    )
    write(out, "00_existing_analysis_audit.md", f"""# Stage 0　既存解析の監査

判定 {'通過' if not failures else '停止。失敗した照合は ' + ', '.join(failures)}。原子別OOF IG {len(atoms):,} 行から再集計。カルボキシ基の中央値は {acid.umami_signed_median:.6f} / {acid.nonumami_signed_median:.6f}、BH q={acid.signed_mw_q:.8f}。BH補正は元のsigned IG検定の全官能基を対象とした。登録済みペアは {wins}/31。数値の再現性と、元の予測・IGを独立した外部fold結果として扱えるかを検証した。

## 停止理由と証跡

**テストfoldのラベルがcheckpointの選択に使われていた。** Full primary の学習ログは `standard_cv` の実行を記録している。ローカルのkMoL実装は、各foldの `test_loader` で候補checkpointを評価し、`target_metric=pr_auc`（average precision）が最大のcheckpointを選択して、同じ `test_loader` で最終性能を計算する。勾配更新用の学習バッチから当該foldを除く分割だが、最終モデル選択はテストfoldから独立していない。

学習ログで、各foldの候補100件と最後の復元を確認した。最後に復元したcheckpointはすべて既存のcheckpointマニフェストおよびIG出力用の設定に一致した。表の行番号はマニフェストに掲載した full primary 学習ログを指す。

| fold | 元IGのepoch | 選択前の復元件数 | 最終復元のログ行 | epoch 100 |
|---|---:|---:|---:|---|
{epoch_table}

照合先は [kMoL standard_cv]({ROOT.parent}/kmol/src/kmol/run.py:307)、[checkpoint選択]({ROOT.parent}/kmol/src/kmol/model/executors.py:414)、[学習設定]({ROOT}/configs/kmol/umami_full_primary_scaffold_cv_weighted.json:92)、[IG checkpoint回収]({ROOT}/src/10_select_best_fold_checkpoints.py:41)。現行実装はテストローダーを学習メソッドの検証引数にも渡す。保存された各epochのログには検証メトリクスの記載がないため、学習中の検証挙動は未確定とし、最終checkpoint選択でのラベル利用を停止判定の根拠とした。

保存確率のfold別再集計でも、ROC-AUC 0.9501 ± 0.0364 と PR-AUC 0.7221 ± 0.1965 を確認した。元実装の半幅は1.96 × fold間の母標準偏差 / √5。性能値にはcheckpoint選択の影響があり、カルボキシ基の統計とペアの方向性も選択済みcheckpointに由来する。選択を除いた場合の差の大きさや方向は未測定。

損失の `pos_weight=31.351351` も固定入力全体のクラス数2,320/74から算出され、各テストfoldのラベル数を集計値として含む。この依存はテストPR-AUCによるepoch選択を取り除いても残る。根拠は [重みの算出]({ROOT}/src/08_prepare_full_primary_input.py:64) と [学習設定への反映]({ROOT}/src/08_make_full_primary_scaffold_config.py:31)。

### 対応案

- 元設定に記録された最終epoch 100が全5 foldに残っている。再学習禁止の範囲で、全foldにこの固定epochを適用する方針を先に記録し、予測・IGを別の出力先に生成すれば、テストPR-AUCによるcheckpoint選択に対する感度を調べられる。この方法には、全データ由来のクラス重みへの依存が残る。
- 独立した外側fold評価には、元の外側foldを維持し、損失のクラス重みを各学習foldのラベルから算出する。epochを事前に固定するか、外側学習データ内で選ぶ設計で予測とIGを再構築する。この対応には再学習が必要。
- 指示書の停止条件に従い、Stage 1–7へ進んでいない。


## 入力と照合キー

- モデル入力は `{INPUTS['model_input']}`。行番号はIGの `dataset_id` およびfold表の `row_id` に対応。ChemTastesDBの化合物IDとは別。化学メタデータ `{INPUTS['dataset']}` の `ID`、Name、label、Referenceを、ステージ08と同じRDKit再正準化後のSMILESで結合。文字列が変化した {len(changed)} 件は {charge_changes}。
- 元のSMILES・CAS・味覚注釈は `{INPUTS['raw']}` と陽性・陰性の最終表に収録。重複親構造の原資料ID・名称・文献はマージ列で追跡できる。
- GNNのOOF確率は `{INPUTS['molecule']}` の `input_probability`。保存logitのsigmoidと照合済み。5 foldのcheckpointと固定test splitはマニフェスト参照。今回の再現は保存されたOOF出力から行った。判定閾値は設定の0.5。
- 原子IGは `{INPUTS['atom']}`。行は分子×RDKitの0始まり原子インデックス。原子番号、形式電荷、芳香族性、45次元feature IGの集計を照合。
- 官能基IGは `{INPUTS['groups']}`。分子内の一致原子の和集合で集計。官能基間の重複は許容。31組の登録構造とMCS順序は `{INPUTS['raw_pairs']}`。対応原子リストと補集合を実構造で検証。foldは `{INPUTS['folds']}` と `{INPUTS['splits']}` が一致。
- 観測された化学表記に合わせ、塩・小断片の扱いは元の前処理を踏襲。重原子2未満の断片をcounterion候補とし、親構造にCleanup、FragmentParent、Unchargerを適用。多成分の除外・重複統合は元の監査表に記録されている。SMILES出力はisomeric指定だが、固定入力で明示的な立体化学を含む分子は {stereo_specified} 件。

## モデルとIG

45次元ノード特徴は元素、次数、暗黙原子価、形式電荷、ラジカル電子数、混成、芳香族性、総水素数。手性特徴を追加するChiralGraphFeaturizerは未使用。辺の生成特徴は結合型、共役、環、結合立体。この設定の `edge_features=0`、`propagate_edge_features=False` では、LEConvが利用する辺情報は接続インデックス。分子記述子はMolWt、NumRadicalElectrons、NumValenceElectrons、TPSA、LabuteASA、BalabanJ、RingCount、NumAliphaticRings、NumSaturatedRings、NumRotatableBonds、NumHeteroatoms、HeavyAtomCount、NumHDonors、NumHAcceptors、NumAromaticRings、MolLogP、QED。入力からD/Lを区別する根拠はない。

IGは標準化した分子のグラフ、辺、分子記述子を固定し、ノード行列を全ゼロから実入力へ直線補間した100ステップの台形積分。説明対象は単一のうま味logit（target 0）。signed IGは原子内特徴の符号付き和、absolute IGは特徴の絶対値和。既存の原子可視化列は分子内最大値で割る。今回の領域比較では分子の総absolute IGを分母として別に算出。有限ステップの完全性誤差（logit単位）は中央値 {mol.abs_completeness_error.median():.4f}、95パーセンタイル {mol.abs_completeness_error.quantile(.95):.4f}、最大 {mol.abs_completeness_error.max():.4f}。相対誤差が大きい行では小さいlogit差の影響を踏まえる。

## 元の官能基SMARTS

{smarts}

## 実行情報

- スクリプト `src/22_revision_audit.py`。入力と参照実装のパスおよびSHA-256は `00_input_file_manifest.csv`。
- 実行コマンド `cd {ROOT} && PYTHONDONTWRITEBYTECODE=1 conda run -n kmol python src/22_revision_audit.py`。再実行時は `--out` で空の出力先を指定する。監査の停止判定は終了コード1。
- 実行環境は conda `kmol`、Python {sys.version.split()[0]}、RDKit {rdkit.__version__}、pandas {pd.__version__}、NumPy {np.__version__}、SciPy {scipy.__version__}、scikit-learn {sklearn_version}。
- 生成物は `00_existing_analysis_audit.md`、`00_input_file_manifest.csv`、`00_reproduction_check.csv`。
""")
    print(f"{len(checks)} checks, {len(failures)} failures")
    if failures:
        raise SystemExit("Stage 0 failed: " + ", ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/molecular_diversity_revision")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audit(args.out)
