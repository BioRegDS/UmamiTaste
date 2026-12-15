#!/usr/bin/env python3
"""Generate Japanese stage notes, evidence matrix and standalone HTML."""
import hashlib
import html
from importlib import import_module
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import scipy

core = import_module("24_revision_carboxyl_context")
chemistry = import_module("25_revision_compounds_nucleotides")
pair_def = import_module("26_revision_pair_analysis")
DB = "https://pmc.ncbi.nlm.nih.gov/articles/PMC8991844/"
ASP = "https://www.jstage.jst.go.jp/article/nogeikagaku1924/65/2/65_2_163/_article/-char/en"
RECEPTOR = "https://doi.org/10.1073/pnas.0810174106"
LONGJING = "https://www.sciencedirect.com/science/article/pii/S0308814624012780"
SUESS = "https://doi.org/10.1016/B978-1-78242-103-0.00015-1"
S807 = "https://pmc.ncbi.nlm.nih.gov/articles/PMC5616206/"


def num(value, places=3):
    return "—" if pd.isna(value) else f"{float(value):.{places}f}"


def md_table(headers, rows):
    clean = lambda v: str(v).replace("|", "／").replace("\n", " ")
    return "\n".join(["| "+" | ".join(map(clean,headers))+" |", "| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(map(clean,row))+" |" for row in rows]])


def link(text, url):
    return f"[{text}]({url})"


def render_inline(text):
    # Keep inline SMARTS and shell fragments literal even when they look like links.
    parts = html.escape(text).split("`")
    return "".join(
        f"<code>{part}</code>" if index % 2 else
        re.sub(r'\[([^\]]+)\]\(([^\s)]+)\)', r'<a href="\2">\1</a>', part)
        for index,part in enumerate(parts)
    )


def render(text):
    blocks = []
    for block in text.strip().split("\n\n"):
        if block.startswith("| "):
            parts = [[v.strip() for v in line.strip("|").split("|")] for line in block.splitlines()]
            headers = parts[0]
            thead = "".join(f'<th scope="col">{render_inline(value)}</th>' for value in headers)
            body = []
            for values in parts[2:]:
                body.append("<tr>"+"".join(f"<td>{render_inline(value)}</td>" for value in values)+"</tr>")
            blocks.append(f'<div class="table"><table><thead><tr>{thead}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')
        elif block.startswith("### "):
            blocks.append("<h3>"+render_inline(block[4:])+"</h3>")
        elif block.startswith("- "):
            blocks.append("<ul>"+"".join("<li>"+render_inline(v[2:])+"</li>" for v in block.splitlines())+"</ul>")
        elif block.startswith("```"):
            blocks.append("<pre><code>"+html.escape("\n".join(block.splitlines()[1:-1]))+"</code></pre>")
        else:
            blocks.append("<p>"+render_inline(block)+"</p>")
    return "\n".join(blocks)


def stage1_section(summary, annotations):
    classes = [[r.chemical_class,r.n_compounds,r.n_correct,num(r.median_probability,4)]
               for r in summary.itertuples()]
    classes_table = md_table(["排他的主分類","うま味ラベル数","正分類数","うま味予測確率中央値"], classes)
    status = annotations.tastant_enhancer_class.value_counts()
    taste_table = md_table(["官能・文献判定","件数"], list(status.items()))
    in_queue = annotations[annotations.compound_id.astype(str).isin(["2933","2940","2958","2959","2960","3060","3072","3083","3089","3131"])]
    verification = md_table(["化合物","判定"], [(r.compound_name,r.tastant_enhancer_class) for r in in_queue.itertuples()])
    rules = "\n".join(f"- `{name}` — `{smarts}`" for name,smarts in chemistry.MOTIFS.items())
    overrides = "\n".join(f"- ID {i}。{category}。{reason}" for i,(category,reason) in chemistry.PRIMARY_OVERRIDES.items())
    narrative = f"""陽性74分子の主分類は構造に基づく排他的な分類。官能基・骨格のタグは複数保持した。標準化で統合された塩や元資料のIDは化合物一覧で追跡できる。官能の種類はヒト官能データの単独試験・共存試験を根拠とし、構造や予測値による補完を避けた。ChemTastesDBのうま味ラベルには呈味・増強・調節物質が混在する。{link('ChemTastesDB原著',DB)}

{classes_table}

{taste_table}

{verification}

L-TheanineおよびTheogallinは、茶の研究でグルタミン酸ナトリウムのうま味増強が確認された。Gallic acidは元DB ID 3277で複合味ラベルを持ち、原著の増強試験に含まれるが、固定primaryには含まれない。固定データには別構造のgallic acid ethyl esterが非うま味ラベルで含まれる。IMP/GMPのBothは水中でのうま味閾値およびグルタミン酸との増強に基づく親構造レベルの判定で、元DBの代表行はカルシウム塩である。AMPでは増強試験を確認した。{link('Kanekoら、茶の官能試験',chemistry.TEA)}、{link('IMP/GMPの官能閾値',chemistry.GMP)}、{link('5′-ヌクレオチドのヒト官能試験',chemistry.SYNERGY)}

合成アミドのS807とS336は構造、CASと受容体データを照合した。ヒトの単独呈味と増強を判別する官能試験条件は未確認。合成メントール誘導体と残りのアミドでは元の文献コード・構造・得られたCASを確認待ち一覧に残した。{link('S807・S336の化合物同定と受容体についての文献',S807)}、{link('Suessらの章',SUESS)}"""
    methods = f"""### 優先規則

糖環C1′–塩基Nと糖に結合したリン酸を確認し、ヌクレオチドを最優先で判定。リン酸除去後の立体指定なしの構造を既知のヌクレオシドと照合し、塩基／糖が修飾されたものを誘導体とした。次に手動構造規則を適用し、残りはα-アミノ酸型、アミド、エステル、配糖体、有機酸、Otherの順に判定した。機能タグは独立にSMARTSで探索した。官能基IGの空欄はその官能基の一致なしを示す。閾値0.5で固定epochの正誤を算出。

{rules}

### 手動分類の根拠

{overrides}

### 官能エビデンス

単独溶液中のうま味認識をDirect、混合時の増強をEnhancer、両方を確認できればBoth。正確な化合物の受容体活性等を確認できてもヒト官能の分類を確定できない場合はUmami-related annotation, not further specified。DBのラベルと文献コードしか確認できない場合はUnknown。塩や立体が異なる参考文献の結果は該当行の根拠欄に条件を付記した。"""
    return narrative, methods


def stage2_section(instances, stats, sens, fg):
    raw = sens[(sens.subset=="acid_only") & (sens.metric=="signed_sum")].iloc[0]
    norm = sens[(sens.subset=="acid_only") & (sens.metric=="normalized_signed")].iloc[0]
    plus = sens[(sens.subset=="acid_or_carboxylate") & (sens.metric=="signed_sum")].iloc[0]
    alpha = stats[(stats.category=="alpha-amino acid-associated") & (stats.metric=="signed_sum")].iloc[0]
    side = stats[(stats.category=="amino-acid side-chain / additional acid") & (stats.metric=="signed_sum")].iloc[0]
    old = fg.loc["carboxylic_acid"]
    row_a = stats[stats.metric.eq("signed_sum")].set_index("category")
    row_b = stats[stats.metric.eq("normalized_signed")].set_index("category")
    table = md_table(["局所構造カテゴリ","分子数 うま味／非うま味","基数 うま味／非うま味",
                      "signed IG中央値 うま味／非うま味","正規化中央値 うま味／非うま味","BH q signed／正規化"],
                     [[category,f"{r.n_umami}／{r.n_non_umami}",f"{r.n_instances_umami}／{r.n_instances_non_umami}",
                       f"{num(r.umami_median)}／{num(r.non_umami_median)}",
                       f"{num(row_b.loc[category,'umami_median'])}／{num(row_b.loc[category,'non_umami_median'])}",
                       f"{num(r.q_bh_context_family)}／{num(row_b.loc[category,'q_bh_context_family'])}"]
                      for category,r in row_a.iterrows()])
    selected = sens[(sens.analysis=="label_comparison") & (sens.metric=="signed_sum") &
                    (sens.subset.str.match(r"^(acid_count_|fold_|leave_fold_|shared_scaffold_only)"))]
    folding = md_table(["部分集団","うま味／非うま味 n","signed IG中央値（うま味／非うま味）"],
                       [[r.subset,f"{int(r.n_umami)}／{int(r.n_non_umami)}",
                         f"{num(r.umami_median)}／{num(r.non_umami_median)}"] for r in selected.itertuples()])
    narrative = f"""固定epoch 100のカルボキシ基保有化合物はうま味18／非うま味544、SMARTS一致は{int(instances.label.sum())}／{int(instances.label.eq(0).sum())}件。Carbonic acidの2一致がカルボニル炭素を共有するため、別個の炭素中心は25／594。分子単位signed IG中央値は{num(raw.umami_median)}／{num(raw.non_umami_median)}。Mann–WhitneyのCliff’s δ＝{num(raw.cliffs_delta)}、元の全官能基の検定でBH q＝{num(old.signed_mw_q_epoch100,4)}（旧q＝{num(old.signed_mw_q_archived,4)}）。中央値差の分子単位bootstrap 95% CIは{num(raw.bootstrap_low)}〜{num(raw.bootstrap_high)}。順位差の検定と中央値差の区間は別の統計量を評価する。

総absolute IGで割ると中央値{num(norm.umami_median)}／{num(norm.non_umami_median)}、中央値差のbootstrap 95% CIは{num(norm.bootstrap_low)}〜{num(norm.bootstrap_high)}。この正規化比較は探索的。カルボキシラートを加えた感度分析では{int(plus.n_umami)}／{int(plus.n_non_umami)}分子、中央値{num(plus.umami_median)}／{num(plus.non_umami_median)}。既報と同じ中性カルボキシ基定義を主解析とした。

α-アミノ酸型は{alpha.n_umami}／{alpha.n_non_umami}分子で中央値{num(alpha.umami_median)}／{num(alpha.non_umami_median)}、BH q＝{num(alpha.q_bh_context_family)}。カルボキシ基保有分子全体で観測されたうま味側優位は、このカテゴリ内で支持されなかった。追加の側鎖カルボキシ基も中央値{num(side.umami_median)}／{num(side.non_umami_median)}だったが、{side.n_umami}／{side.n_non_umami}分子の記述値。直接芳香環に結合した中性カルボキシ基の陽性例は0。特定の局所構造が全体差を生むと特定できるだけのカテゴリ内データは得られなかった。

{table}

1基の分子と2基の分子の両方で全体差と同方向の中央値を示した。全5 foldとleave-one-fold-outでもsigned IGの中央値方向が維持された。両ラベルが存在する同一scaffoldの集合内でも方向は同じだが、空scaffoldも含む記述的比較であり構造完全マッチを意味しない。全562分子でsigned IGと総absolute IGのSpearman ρは0.458、炭素中心の個数とは{num(sens.query("analysis=='spearman_descriptive' and subset=='all' and covariate=='n_acids' and metric=='signed_sum'").iloc[0].spearman_rho)}。OOF確率とのρは−0.149で、確率0.5以上では正規化中央値差が0.012に縮小した（11／34分子）。確率はモデル出力であり、この層別から交絡調整後の効果は求められない。

{folding}"""
    methods = f"""### 官能基と局所環境の定義

主定義は元のSMARTS `{core.ACID}`、感度分析は `{core.CARBOXYLATE}` との和集合。C、カルボニルO、酸側Oの0始まりRDKitインデックスを保存した。Carbonic acidの一致2件は酸側Oで区別し、カルボキシ基数の集計では同じ炭素中心を1回数えた。分子単位では一致原子の和集合を集計し、同一原子を二重計数しない。酸1基あたりsigned IG、原子数で割った平均、absolute IGと各分子総absolute IGに占める比、および正規化signed IGを算出した。

α型のSMARTSは `{core.ALPHA}`、アミンは `{core.AMINE}`、アミドは `{core.AMIDE}`、α-ヒドロキシ酸は `{core.HYDROXY}`。芳香環に直接結合するか、アミンN・アミドN・他の中性カルボキシ基の炭素・芳香族原子までの最短結合本数を分子グラフ上で測定。対象がないか別成分の場合は欠測。酸性モチーフにはスルホン酸、リン酸類、硫酸エステル酸を記録した。各炭素から結合距離が1、2、3以下の重原子でC/N/O/S、芳香族原子数、形式電荷和、根付き部分SMILES、非折り畳みMorgan環境IDを計算した。

排他的カテゴリの優先順は、αアミノ型、同一分子内の別の中性酸、直接芳香環結合、脂肪族ジカルボン酸、αヒドロキシ型、その他脂肪族、その他。αアミノ型はモチーフ定義のため、一部のN置換ヌクレオチドも含む。基のインスタンスは分布の記述用。カテゴリの群間比較は分子内で該当基のIGを平均し、陽性5、陰性10以上の場合だけ両側Mann–Whitney Uを適用した。対象カテゴリと2尺度の成立した比較でBH補正。中央値差はラベル別の分子再標本化2,500回。fold・scaffold・確率・基数の下位集団は記述的に扱った。"""
    return narrative, methods


def pair_table(frame):
    return md_table(["Pair","うま味化合物／比較側","構造差","旧Δ","固定Δ","固定 MCS範囲"],
                    [[r.pair_id, r.positive_name+" ／ "+r.negative_name, r.chemical_difference,
                      num(r.specific_signed_difference_archived),num(r.specific_signed_difference_epoch100),
                      num(r.epoch100_delta_map_min)+"〜"+num(r.epoch100_delta_map_max)] for r in frame.itertuples()])


def stage3_sections(annotate, regions, related, pair_stats):
    raw = pair_stats[pair_stats.metric.eq("specific_signed_sum")]
    stats = []
    for subset,g in raw.groupby("subset",sort=False):
        before,after = g.set_index("checkpoint").loc[["archived","epoch100"]].itertuples()
        stats.append([subset, f"{before.n_umami_higher}/{before.n_pairs}",f"{after.n_umami_higher}/{after.n_pairs}",
                      num(before.fdr_q,4)+" → "+num(after.fdr_q,4)])
    subset_table = md_table(["既存のペア集合","旧 うま味側優位","固定 うま味側優位","BH q"], stats)
    flipped = annotate[annotate.specific_signed_direction_changed]
    count_ambiguous = annotate[(annotate.umami_distinct_specific_sets.gt(1)) | (annotate.nonumami_distinct_specific_sets.gt(1))]
    summary = f"""全31組を既存順・既存MCSで照合し、両側の対応原子とMCS外原子を保存した。以下のΔはMCS外のsigned IGのうま味側−比較側。候補MCSは同じSMARTSを重複許容で全照合し、異なる特異原子集合の最小〜最大Δを算出した。異なる特異原子集合を持つペアは{len(count_ambiguous)}組（Pair {', '.join(map(str,count_ambiguous.pair_id))}）。ここでの候補は保存SMARTSへの写像に限る。31組には化合物の再使用や複数の構造差がある。

{subset_table}

分子総absolute IGで割ったsigned IGは固定epochで19/31（BH q＝0.265）、特異原子平均では16/23（q＝0.160）。片側の特異領域が空の場合、和は0、原子平均は欠測。同一foldに限るとabsolute IG比では23/28（q＝0.0127）がうま味側優位であり、寄与の符号と大きさの結果が分かれた。全ペアの検定は同一化合物の再使用を考慮して記述的に扱った。

### 新旧で方向が反転した10組

{pair_table(flipped)}"""
    focus_notes = {
        "A AMP / Adenosine":f"AMPのリン酸Pと末端Oの4原子は固定+8.831／旧+6.226。アデノシン側特異原子は0。結合を介する糖側OはMCSに含まれる。AMPのヒト官能増強は既知。{link('5′-ヌクレオチドのヒト官能試験',chemistry.SYNERGY)}",
        "B 酸性アミノ酸関連":"Pair 2、3、7の酸／アミド差は同方向。Pair 4、6、17、19の末端カルボキシを含む比較は反転した。固定epochの構造差の効果は一様でなく、側鎖長・ヘテロ原子・両側の特異領域サイズも異なる。D/Lは元の化合物名の情報で、モデル入力には含まれない。",
        "C Theogallin / 5-O-caffeoylquinic acid":"個別領域の集計を下段に示す。",
        "D 合成エステル・アミド":f"Pair 8、13、14、16、23、26は新旧とも正のΔ。Pair 16の元名はNを明示しないが、SMILESはカルバメートNと末端エチルエステルを含む。Pair 26のS807（CAS 745047-51-2）は文献と照合済み。機能タグが重なるため官能基の特異領域IGは加算しない。{link('S807の化合物同定と受容体データ',S807)}",
        "E ヌクレオチド誘導体":"Pair 24/25の固定リン酸IGは+8.760／+8.680（旧+6.274／+6.219）。固定のプリン環外置換基は塩素−2.391、硫黄−2.453、共通のAdenosine側アミノ基−3.341。リン酸とC6置換基の両方が変わる。"
    }
    focus = "\n\n".join(f"### {name}\n\n{focus_notes[name]}\n\n{pair_table(annotate[annotate.pair_id.isin(ids)])}"
                          for name,ids in pair_def.FOCUS.items())
    region = regions[regions.pair_id.eq(11) & regions.region.isin(["quinic_acid","ester_linkage","aromatic_hydroxyl",
          "aromatic_ring","caffeoyl_unsaturated_spacer","galloyl__acyl_only","caffeoyl__acyl_only","quinic_acid__including_ester_bridge"])]
    region_table = md_table(["モデル側","領域","原子数","旧signed IG","固定signed IG","固定 signed／総absolute"],
                            [[r.pair_role,r.region,r.n_atoms,num(r.signed_sum_old),num(r.signed_sum),num(r.normalized_signed)]
                             for r in region.itertuples()])
    motif = related.groupby("label")[list(pair_def.THEOGALLIN)].count()
    counts = md_table(["抽出構造","うま味","非うま味"],
                      [[name,int(motif.loc[1,name]),int(motif.loc[0,name])] for name in pair_def.THEOGALLIN])
    theogallin = f"""Pair 11の特異領域signed IGは固定22.523／4.967（旧19.924／0.159）。TheogallinのMCS外22.523のうち環炭素が20.122、芳香族OHのOが2.401。分子全体ではgalloyl acyl部分が27.550、橋渡しOを含むキナ酸側が29.993で、両領域に正の寄与がある。比較側ではMCS外の芳香族炭素が5.526、芳香族OHのOが−0.957、不飽和鎖が0.397。固定epochでは比較側のキナ酸部分も寄与が増えた（0.435→20.002）。親acylとキナ酸の集計は上の内訳と重なる再集計である。

{region_table}

固定primary全体のSMARTS検索は{len(related)}分子を抽出した。構造カテゴリが重なる場合は各列で計数。非うま味側にはβ-glucogallin、没食子酸エステル、カテキンガレートなどがある。文献で茶中のgalloylglucose類について増強を報告した例もあり、同一の官能条件で揃えた比較群ではない。キナ酸エステルの対照が限られるため、追加の芳香族OHやアシル部の結合様式を呈味の原因とする解釈は保留する。{link('Theogallinの茶中での増強試験',chemistry.TEA)}、{link('Longjing茶のgalloyl化合物の官能試験',LONGJING)}

{counts}"""
    return summary, focus, theogallin


def stage4_section(inv, reg, sens, fg):
    positive = reg[reg.label.eq(1)]
    groups = md_table(["領域","signed IG中央値","absolute IG中央値","signed／総absolute 中央値","signed範囲"],
                      [[name,num(g.signed_sum.median()),num(g.absolute_sum.median()),num(g.normalized_signed.median()),
                        num(g.signed_sum.min())+"〜"+num(g.signed_sum.max())] for name,g in positive.groupby("region")])
    phos = positive[positive.region.eq("phosphate")]
    kinds = md_table(["塩基タイプ","n","リン酸signed IG中央値","最小〜最大"],
                     [[name,len(g),num(g.signed_sum.median()),num(g.signed_sum.min())+"〜"+num(g.signed_sum.max())]
                      for name,g in phos.groupby("base_kind")])
    subset = md_table(["固定OOF部分集団","ヌクレオシド／ヌクレオチド系","ラベル","n","signed総IG中央値","absolute総IG中央値",
                       "リン酸signed中央値","リン酸正規化中央値"],
                      [[r.subset,r.nucleotide_family,r.label,r.n,num(r.median_total_signed),num(r.median_total_absolute),
                        num(r.median_phosphate_signed),num(r.median_phosphate_normalized)] for r in sens.itertuples()])
    fg_p = fg.loc["phosphate"]
    return f"""固定primaryの厳密な糖–塩基連結ルールは、うま味45分子（74の60.8%）すべてのpurine 5′-monophosphateと、非うま味2分子（AdenosineとInosine）のpurine nucleosideを抽出した。うま味側は修飾体41、既知の非修飾母核4。2′/3′異性体、di-/triphosphate、pyrimidine型の適合例がなく、位置やリン酸数の効果はこの集合で評価できない。構造上のリン酸糖結合を持たないN-Gluconylethanolamine phosphateはヌクレオチドと別扱い。既存SMARTS上はリン酸保有が46／3で、固定のsigned IG群間BH q＝{num(fg_p.signed_mw_q_epoch100)}。

{groups}

塩基環、糖、リン酸がそれぞれ正の中央値を示し、リン酸だけに帰属が集中する傾向とは異なる。リン酸のsigned IGは{num(phos.signed_sum.min())}〜{num(phos.signed_sum.max())}に変動した。置換基は負の中央値を示した。塩基種別はC2とC6の環外置換を構造から割り当てた記述的ラベルで、保有数、fold、修飾構造の違いを伴う。

{kinds}

### 支配的scaffoldの感度分析

支配的なpurine nucleoside scaffold `{chemistry.DOMINANT}` はfold 1に32分子すべてが集中した。除外すると陽性ヌクレオチドは45から13、リン酸signed IG中央値は8.605から8.831、正規化中央値は0.133から0.071。これは固定OOF結果の事後的部分集団比較であり、同一scaffoldを除いた再学習による検証とは区別して解釈する。非うま味2分子はいずれも糖にリン酸を持たないため、ヌクレオチド系でリン酸IGを同じ構造型の非うま味と比較する裏付けは得られなかった。

{subset}

### 領域の割当

糖環のOに隣接するC1′と塩基Nとの結合を分割し、塩基環と環外置換を割り当てた。糖側は糖環に加え糖上の修飾と糖–O–Pの連結Oを含む。リン酸側には糖からP–O–Pで到達するPと末端O、P間の橋渡しOが入る。4領域を重複なしで全原子へ割り当て、空領域はsigned和0・原子平均欠測。正規化は分子の総absolute IGで割った。"""


def stage5_section(discordant):
    structures = md_table(["Pair","うま味側の名称・構造照合","比較側の名称・構造照合","DB味覚（うま味側／比較側）","fold"],
                          [[r.pair_id,r.umami_identity_note,r.nonumami_identity_note,
                            r.umami_database_taste+"／"+r.nonumami_database_taste,
                            f"{r.umami_fold}／{r.nonumami_fold}"] for r in discordant.itertuples()])
    amounts = []
    for r in discordant.itertuples():
        for role, side in (("umami","うま味側"),("nonumami","比較側")):
            field = lambda name: getattr(r,f"{role}_{name}")
            status = lambda variant: "正" if field(f"correctness_{variant}") else "誤"
            amounts.append([r.pair_id,side,
                            f"{num(field('input_probability_archived'),5)}（{status('archived')}）",
                            f"{num(field('input_probability_epoch100'),5)}（{status('epoch100')}）",
                            f"{num(field('total_signed_ig_epoch100'))}／{num(field('total_abs_ig_epoch100'))}",
                            f"{num(field('common_signed_sum_epoch100'))}／{num(field('specific_signed_sum_epoch100'))}",
                            getattr(r,f"{role}_specific_atom_count")])
    comparison = md_table(["Pair","側","旧確率・正誤","固定確率・正誤","固定 総signed／absolute",
                           "固定 MCS内／外signed","特異原子数"], amounts)
    diagnostics = md_table(["Pair","旧Δ","固定Δ","固定正規化Δ","固定ΔのMCS代替範囲"],
                           [[r.pair_id,num(r.specific_signed_difference_archived),num(r.specific_signed_difference_epoch100),
                             num(r.epoch100_delta_signed_normalized),num(r.epoch100_delta_map_min)+"〜"+num(r.epoch100_delta_map_max)]
                            for r in discordant.itertuples()])
    return f"""元の逆方向4組のうち20、22、29で固定epochでもうま味側の特異領域signed IGが低く、30は反転。固定epochのうま味側は4組すべて閾値0.5で偽陰性であり、Pair 20の比較側D-Norvalineは偽陽性。予測誤りと特異領域のIG方向は同一の指標ではない。

{structures}

{comparison}

{diagnostics}

- Pair 20、29。共通のhomocysteinateはスルホン酸を含む。固定epochの共通領域は+3.747、特異領域は−13.611。分子内absolute IGで割っても両ペアの符号は維持された。原資料のDL表記と、L体の混合官能試験を区別する。{link('L-homocysteinate・アミノ酸の混合官能研究',ASP)}
- Pair 22。Trehaloseで特異領域+25.180、共通領域+24.939。Morelidは特異領域+14.828、共通領域+12.538。分子全体のIG尺度に差があるが、正規化と等価MCS写像で逆方向が維持された。Morelidの原著は水溶液でうま味様・弱い酸味を報告しており、固定モデルの偽陰性だけでラベルを変更する根拠はない。{link('Morelidの水溶液官能試験',chemistry.MORELID)}
- Pair 30。固定epochではL-aspartateの特異領域が−2.100、D-cystineが−10.682。固定の正の差は双方の領域が正に寄与するという意味ではない。Cystineの対称なMCS写像を変えても正の差を維持した。立体情報のないグラフからD/Lの識別を推定できない。
- 学習データの構造タグ数は各対象のtest foldを除いて計数した。Morelidの配糖体タグを持つ陽性は学習部分に0、HomocysteinateとAspartateのα-アミノ酸型タグを持つ陽性は各7。これは限定したモチーフの頻度で、表現型ラベル、立体情報の欠如、学習データ構成のどれが原因かを識別するものではない。"""


def stage6(out):
    evidence = [
        ("A01","Purine nucleotide","5′-phosphate in AMP/Adenosine","AMP, Adenosine","2","Pair 1 fixed +8.831 / 0, archived +6.226 / 0","Single pair; descriptive","Direction retained in fixed epoch and alternative MCS","Human AMP/IMP/GMP glutamate study | "+chemistry.SYNERGY,"A","Shared ribose/base also contribute; standalone vs potentiation differs","One registered pair, graph attributions","Consistent with a known nucleotide enhancement relationship."),
        ("A02","Amino acids","L-glutamate/L-aspartate label context","Glutamate parent, L-aspartate","2","Established ligand/tastant references; fixed prediction can be false negative","No physiological inference from IG","L-aspartate direction varies across pairs","Human sensory acid amino acid research | "+chemistry.INTENSITY+" | "+ASP,"A","Salts and concentrations vary","Stereo absent in GNN input","Use literature context for acid amino acids; explain graph limitation."),
        ("A03","Polyphenol and amide","Documented enhancement in tea","Theogallin, L-theanine","2","Pair 11 direction retained; pair 12 sign reverses","Sensory support is external","Fixed vs archived differ by pair","Kaneko et al. | "+chemistry.TEA,"A","Tea matrix and glutamate condition","Database label combines taste roles","Report enhancement evidence and assay conditions."),
        ("B01","Carboxylic acid carriers","Molecule-level acid IG across scales","Full acid-positive and negative cohort","562","Fixed median 3.843 / 2.122, archived 4.189 / 1.462; fixed normalized medians 0.121 / 0.021","Fixed Cliff's delta 0.354, BH q 0.0223; raw median difference CI spans 0","Normalized, acid+anion and fold exclusions retain direction","Prior umami acidic amino acid evidence | "+chemistry.INTENSITY,"B","Different class mix and total attribution scales","18 positives; existing class weight; post-hoc sensitivity","The model assigns relatively higher acid-node IG to labeled umami carriers even after scale normalization."),
        ("B02","Carboxyl local context","Alpha-amino attached carboxyl","Positive and negative alpha-amino-associated carriers","48","Per-molecule within-category mean medians 4.305 / 4.623","BH q 0.105; median difference CI −3.58 to +2.05","Normalized estimate likewise reversed, q 0.105","Acidic amino acids and IMP | "+ASP,"B","Composition and fold differences; N-substitution","Heterogeneity is descriptive; no formal interaction test","No evidence that this category drives the whole-cohort difference."),
        ("B03","Nucleotides","Phosphate/sugar/base partition","45 purine monophosphates; 2 negative nucleosides","47","Fixed median phosphate 8.605, sugar 11.484, base ring 17.182","Descriptive","Dominant scaffold excludes 32/45 positives; normalized phosphate median 0.133 to 0.071","Nucleotide potentiation / T1R1-T1R3 | "+RECEPTOR,"B","Scaffold concentration and base substitution","Negative phosphorylated comparison and position variation unavailable","Describe attributions across regions of the observed purine 5′-monophosphates."),
        ("C01","Quinic acid esters","Gallate aromatic acyl composition and caffeoyl linker","Theogallin, 5-O-caffeoylquinic acid","2","Fixed MCS-out 22.523 vs 4.967; Theogallin ring 20.122, phenolic O 2.401, quinic region 28.697","One pair; descriptive","Direction reproduced; comparator shared-quinic IG increases at fixed epoch","Known enhancement and galloyl series | "+chemistry.TEA+" | "+LONGJING,"Candidate hypothesis","Acyl substitution position, unsaturated spacer, OH pattern and assay matrix covary","Only one positive matched quinic ester; no matched sensory series","Test whether independently varying phenolic hydroxylation and linker at a matched quinic position changes MSG enhancement."),
        ("D01","Registered structural analogues","Checkpoint dependence of MCS-specific direction","31 registered pairs","31 pairs","27/31 archived, 19/31 fixed, 10 flips","Wilcoxon BH q 0.0071 to 0.2099; reused molecules","19/31 normalized; 6/8 unique same-test-fold raw","—","D","Differing confidence, fold models and structure sizes","Only selected analogues and fit checkpoints","Report both and avoid generalizing old 27/31."),
        ("D02","Cross-class cases","Four originally discordant pairs","Homocysteinate, Morelid, Aspartate and comparators","7 unique molecules; 4 pairs","Fixed raw deltas −14.055, −10.352, −9.687, +8.582","Descriptive","Directions persist after normalization and across same-SMARTS mappings, with Pair 30 reversal between checkpoints","Morelid sensory | "+chemistry.MORELID,"D","False negatives, normalization, symmetry, labels/assays","Cannot infer model error cause or D/L attribution","Use checked examples of checkpoint sensitivity and model failures."),
        ("D03","Synthetic amides/esters","Multi-region synthetic changes","Pairs 8, 13, 14, 16, 23, 26","6 pairs; comparator reused","All six fixed and archived positive signed IG delta","Descriptive only","No direction flip in selected examples","S807 and S336 compound/receptor reports | "+S807,"D","Multiple chemical changes; shared comparator","Several exact human sensory conditions unresolved","Describe model-level case evidence and retain literature follow-up."),
    ]
    columns = ["finding_id","chemical_class","structural_feature","supporting_compounds","number_of_compounds",
               "quantitative_ig_evidence","statistical_evidence","sensitivity_analysis_results","existing_literature",
               "novelty_category","alternative_explanations","limitations","recommended_manuscript_interpretation"]
    core.save(out,"06_chemical_insight_evidence_matrix.csv",pd.DataFrame(evidence,columns=columns))
    synthesis = f"""### A　既知の知見との整合

AMPのリン酸化比較で正の帰属を観測した。5′-プリンヌクレオチドとグルタミン酸の増強はヒト官能試験と受容体試験に先行報告がある。Theogallin、L-Theanineでも増強自体は既知。{link('ヒト官能試験',chemistry.SYNERGY)}、{link('受容体研究',RECEPTOR)}、{link('茶中の増強物質',chemistry.TEA)}

### B　新しい計算的知見

カルボキシ基全体のsigned IG差は固定epochと複数の尺度で維持されたが、α-アミノ酸型の中では支持されなかった。局所構造別の中央値差は、元データに対する帰属の記述として示せる。ヌクレオチドでは塩基環と糖のIGも定量し、支配的scaffoldを除くと正規化リン酸寄与が変動することを示した。後者には構造分布やfoldの差も含まれる。

### C　新規化学仮説の候補

同じキナ酸エステル位置で芳香族OH配置と不飽和リンカーを個別に変えた場合、共存グルタミン酸のうま味増強が変わるかを検証する候補。Pair 11の芳香族炭素に比較的大きなIGを観測したが、陽性例はTheogallin 1分子で位置・リンカー・OH配置が同時に異なる。既存の官能比較を確認し、研究者が新規性を判断するまでCandidate hypothesis。{link('茶由来の関連官能研究',chemistry.TEA)}、{link('Longjing茶研究',LONGJING)}

### D　不一致・判断保留

旧27/31の符号方向は固定epochで19/31に変化した。側鎖カルボキシ基カテゴリではうま味5／非うま味3で順位差を確定できない。リン酸の旧・固定の群間中央値も方向が変わり、比較群が3分子のみ。合成 amide/ester の複数の事例に方向の一致があるが、化合物の再使用と複数の構造差があり、官能での単独作用や増強は個別の文献確認を要する。"""
    questions = f"""- うま味注釈の未確定レコードについて、正確な塩形・立体・異性体を原著の構造式と照合し、単独試験とグルタミン酸またはIMPの共存試験の有無、濃度、pH、パネル人数を確認する。{link('ChemTastesDB',DB)}
- AMPの単独呈味と増強、IMP/GMPの塩形・マトリックス別の閾値を明確にする。{link('ヒト官能試験',chemistry.SYNERGY)}、{link('水・モデルブロスの閾値',chemistry.GMP)}
- (S)-Morelidの単独うま味様・酸味を区別し、Trehaloseや他の糖のDBアノテーションの試験条件を確認する。DL-homocysteinateとL体の官能報告を区別する。{link('Morelid原著',chemistry.MORELID)}、{link('L-homocysteinate研究',ASP)}
- Theogallinと5-O-caffeoylquinic acid、対応するgalloylquinic/caffeoylquinic位置異性体を同一pH・濃度で比較した原著を探す。Gallic acid、galloylglucose類、各種ガレートの単離条件と呈味／増強の区別を照合する。{link('茶中のTheogallin',chemistry.TEA)}、{link('Longjing茶研究',LONGJING)}
- Ley2012とSuess2015記載の合成メントール誘導体、hydroxyphenethyl amides、S807、S336の原典・特許をさかのぼり、細胞試験とヒト官能試験を区別する。Pair 16のカルバメートNと元の名称を原資料で確認する。{link('Suess章',SUESS)}、{link('S807・S336の文献',S807)}
- 2′/3′/5′の同一塩基やリン酸数を揃えた官能データ、およびPair 24/25の6位置換単独の実験を確認する。固定primaryでは5′-monophosphateが中心。"""
    return synthesis, questions


def input_manifest(out):
    sources = [
        "data/processed/umami_positive_final.csv", "data/processed/negative_primary_final.csv",
        "data/raw/ChemTastesDB_database.xlsx", "data/kmol/full_primary/scaffold_cv/scaffold_fold_assignments.csv",
        "data/ig/analysis/oof_atom_ig_master.csv", "data/ig/analysis/oof_molecule_ig_master.csv",
        "data/ig/matched_pairs/matched_pair_ig_summary.csv", "src/12_compare_functional_group_ig.py",
    ]
    prior = ["00_reproduction_check.csv", "00_input_file_manifest.csv", "00_existing_analysis_audit.md"]
    fixed = ["epoch100_oof_atom_ig.csv", "epoch100_oof_molecule_ig.csv", "epoch100_functional_group_molecule_ig.csv",
             "functional_group_comparison.csv", "matched_pair_comparison.csv", "matched_pair_subset_comparison.csv",
             "prediction_metrics_fold_mean.csv", "atom_ig_agreement.csv", "device_control_endpoints.csv",
             "configs/checkpoint_manifest.csv"]
    comparison_report = "epoch100_checkpoint_comparison_ja.html"
    if (core.FIXED / comparison_report).is_file():
        fixed.append(comparison_report)
    paths = [core.ROOT / p for p in sources] + [core.REVISION / p for p in prior] + [core.FIXED / p for p in fixed]
    paths += sorted(Path(__file__).parent.glob("2[4-8]_*.py"))
    rows = []
    for p in paths:
        dig = hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                dig.update(block)
        rows.append(dict(path=str(p.relative_to(core.ROOT)) if p.is_relative_to(core.ROOT) else f"src/{p.name}",
                         bytes=p.stat().st_size, sha256=dig.hexdigest()))
    core.save(out,"07_input_and_script_manifest.csv",pd.DataFrame(rows))


def report(out):
    read = lambda f, **opts: pd.read_csv(out/f,**opts)
    acid = read("02_carboxylic_acid_instances.csv")
    acid_stats = read("02_carboxylic_acid_context_statistics.csv")
    acid_sens = read("02_carboxylic_acid_sensitivity.csv")
    pair = read("03_pair_structural_annotation.csv")
    regions = read("03_pair_chemical_region_ig.csv")
    related = read("03_theogallin_related_compounds.csv")
    d = read("05_discordant_pairs_analysis.csv",keep_default_na=False)
    fg = pd.read_csv(core.FIXED/"functional_group_comparison.csv").set_index("functional_group")
    sensitive = pd.read_csv(core.FIXED/"matched_pair_subset_comparison.csv")
    chemicals, class_rules = stage1_section(read("01_chemical_class_summary.csv"),read("01_tastant_enhancer_annotation.csv"))
    carboxyl, acid_methods = stage2_section(acid,acid_stats,acid_sens,fg)
    pairs, focus, theo = stage3_sections(pair,regions,related,sensitive)
    nucleotide = stage4_section(read("04_nucleotide_compound_inventory.csv"),read("04_nucleotide_region_ig.csv"),
                                read("04_nucleotide_scaffold_sensitivity.csv"),fg)
    discordant = stage5_section(d)
    synthesis, literature = stage6(out)
    reports = [
        ("01_chemical_classification_rules.md","化学分類と呈味・増強文献",chemicals+"\n\n"+class_rules),
        ("02_carboxylic_acid_report.md","カルボキシ基の局所分子環境",carboxyl+"\n\n"+acid_methods),
        ("03_selected_pair_case_studies.md","31組の構造類似ペアと重点例",pairs+"\n\n"+focus+"\n\n### Theogallinの領域別集計\n\n"+theo),
        ("04_nucleotide_report.md","ヌクレオチド系の領域別解析",nucleotide),
        ("05_discordant_pairs_report.md","旧結果で期待と逆方向の4組",discordant),
        ("06_established_vs_novel_findings.md","既知の知見・計算的知見・仮説候補",synthesis),
        ("06_remaining_literature_questions.md","残る文献確認",literature),
    ]
    for filename,title,content in reports:
        core.save(out,filename,f"# {title}\n\n{content}\n")
    purpose = """Molecular Diversityの編集コメントに対応し、学習済みGNNの帰属を、既報の構造–うま味関係、今回の定量的な計算所見、化学仮説候補に結び付けた。全Stageで固定した5 scaffold foldのepoch 100のOOF予測とノードIGを主解析に使用した。旧checkpointのIGはペア解析と感度比較で使用した。"""
    audit = """Stage 0は全2,394分子（うま味74、非うま味2,320）、旧カルボキシ基18／544、旧signed IG中央値4.189／1.462（BH q＝0.0342）、31ペア中27組を再現した。化合物ID・fold・原子インデックスの照合は一致。元のcheckpointがテストfoldのPR-AUCで選ばれていたため、保存済み最終epoch 100を各foldで一律使用して予測・57,021原子のIGを再出力した。旧checkpointのCPU対照では分類と31組の符号が一致し、原子signed IGのSpearman ρは0.99997。旧と固定のfold平均PR-AUCは0.7221／0.6462。詳細は元プロジェクトのStage 0監査と固定epoch 100の比較報告書に収載。"""
    limits = """全データ2,394分子由来のクラス重み `pos_weight=2320/74=31.351351` は元の学習済みcheckpointに残る。外側テストデータの陽性・陰性の総数が重みに反映されている。固定epochの方式でテストPR-AUCによるcheckpoint選択は省いたが、クラス重みの影響の大きさは既存checkpointでは分離できない。学習部分だけの重みはfold 0〜4で28.969、44.381、29.429、29.429、28.969。統計結果は固定モデル・固定コホートの探索的所見として扱う。

IGはグラフ接続と分子記述子を固定した、全ゼロのノード特徴baselineからのlogit差に対する帰属。結合自由エネルギー、受容体への親和性、官能の因果効果に相当する量ではない。グラフは立体化学を表現せず、標準化時に塩を親化合物へ統合した。味覚ラベルは単独呈味と増強を混在させるため、塩形・濃度・pH・併用物の異なる文献条件に留意する。

カルボキシ基陽性18分子、芳香族カルボキシ基陽性0、同型非うま味の糖リン酸型0などの小標本制約がある。固定の正規化IGを含む下位集団は探索的。31組の登録ペアは分子を再使用し、MCSの外側の違いが複合的な場合がある。支配的なpurine scaffold除外は保存データからの事後解析である。"""
    manuscript = """### Methods候補

For the attribution sensitivity analysis, we used the fixed final epoch (epoch 100) for all five existing scaffold folds. We extracted node-feature integrated gradients for the umami logit with a zero-feature baseline and held graph connectivity and molecular descriptors fixed. Analyses retained the original compound labels, atom indices, and molecular pair mappings. The loss weight of the saved models was derived from the full dataset and includes label counts from the held-out folds.

### Results / Discussion候補

In the fixed-epoch analysis, carboxylic acid carriers labeled umami showed higher molecule-level signed attribution than other carriers (medians 3.843 versus 2.122; BH q = 0.0223). The direction persisted after normalizing by each molecule’s total absolute attribution. The α-amino acid-associated carboxyl subgroup did not show the same direction (4.305 versus 4.623; BH q = 0.105). The count of pairs with higher signed attribution in the umami-specific region declined from 27 of 31 to 19 of 31 under fixed-epoch inference, with 10 direction reversals. For the Theogallin example, attribution was distributed across both the galloyl and quinic regions; the observed pair supports a hypothesis for sensory testing in a matched series. Attribution quantifies model behavior relative to its baseline and should be discussed together with the sensory evidence for taste enhancement."""
    run = f"""固定epochと旧checkpointの再出力は前回の解析で保存したものを使用。解析スクリプトは `src/24_revision_carboxyl_context.py`、`src/25_revision_compounds_nucleotides.py`、`src/26_revision_pair_analysis.py`、`src/27_run_revision_analysis.py`、`src/28_write_revision_report.py`。環境はPython {sys.version.split()[0]}、pandas {pd.__version__}、NumPy {np.__version__}、SciPy {scipy.__version__}、RDKit {rdkit.__version__}、openpyxl（元DBのExcel読込）。入力・スクリプト一覧とSHA-256は `07_input_and_script_manifest.csv` を参照。このコマンドは保存された予測とIGを読み込む。

```
cd ~/UmamiTaste
conda activate kmol
PYTHONDONTWRITEBYTECODE=1 python src/27_run_revision_analysis.py --out "$(mktemp -d)"
```

### 成果物

""" + "\n".join(f"- {link(path.name,path.name)}" for path in sorted(out.iterdir()) if path.suffix in (".csv",".md")) + "\n- " + link("07_input_and_script_manifest.csv","07_input_and_script_manifest.csv")
    html_sections = [
        ("purpose","追加解析の目的",purpose),("audit","再現性と固定epoch",audit),
        ("classification","74種類の分類と呈味・増強",chemicals),
        ("carboxyl","カルボキシ基の局所環境",carboxyl+"\n\n"+acid_methods),
        ("pairs","31組の構造類似ペア",pairs+"\n\n"+focus),
        ("theogallin","Theogallinの領域別IG",theo),
        ("nucleotide","ヌクレオチド系化合物",nucleotide),
        ("discordant","逆方向を示したペア",discordant),
        ("synthesis","既知の化学・新規の計算・仮説候補",synthesis),
        ("limits","解析上の限界",limits),
        ("manuscript","Manuscriptへの追記候補",manuscript),
        ("literature","追加文献調査",literature),("run","実行手順と結果ファイル",run),
    ]
    nav = "　".join(f'<a href="#{ident}">{html.escape(title)}</a>' for ident,title,_ in html_sections)
    sections = "\n".join(f'<section id="{ident}"><h2>{html.escape(title)}</h2>\n{render(content)}</section>'
                         for ident,title,content in html_sections)
    headline = ("カルボキシ基全体の帰属差は固定epoch 100で維持された。α-アミノ酸型の内部では同方向が支持されなかった。"
                "31ペア中10組で符号方向が反転した一方、AMPとTheogallinの個別例は方向を維持した。")
    document = f"""<!doctype html>
<html lang="ja">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>UmamiTaste Molecular Diversity 再投稿向け追加解析</title>
<style>
:root {{ color-scheme: light; color:#142832; background:#f4f7f6 }}
body {{ margin:auto; max-width:74rem; padding:2rem 1.25rem; font:16px/1.7 system-ui,sans-serif }}
header, section {{ background:white; padding:1.1rem 1.5rem; margin:1rem 0; border:1px solid #d4e1de; border-radius:.5rem }}
h1,h2,h3 {{ line-height:1.28;color:#173948 }}
h2 {{ border-bottom:1px solid #b9ccc8; padding-bottom:.4rem }}
.summary {{ padding:.65rem 1rem; border-left:4px solid #207c71; background:#eaf5f1 }}
nav a {{ display:inline-block;margin-right:.5rem }}
a {{ color:#175e83 }}
.table {{ overflow-x:auto }}
table {{ border-collapse:collapse;width:100%;font-size:.92rem;margin:.6rem 0 }}
td,th {{ border-bottom:1px solid #e0e9e8;text-align:left;padding:.38rem .55rem;vertical-align:top }}
th {{ background:#eaf1f2 }}
td {{ font-variant-numeric:tabular-nums }}
code {{ overflow-wrap:anywhere }}
pre {{ overflow:auto;padding:1rem;background:#f0f5f5 }}
@media print {{ body {{ background:white;max-width:none;padding:0 }} section,header {{ border:0;padding:0 }} h2,h3 {{ break-after:avoid }} thead {{ display:table-header-group }} }}
</style></head>
<body><header><h1>UmamiTaste Molecular Diversity 再投稿向け追加解析</h1>
<p class="summary">{headline}</p><nav aria-label="目次">{nav}</nav></header>
<main>{sections}</main>
</body></html>"""
    input_manifest(out)
    core.save(out,"UmamiTaste_Molecular_Diversity_Revision_Report_ja.html",document+"\n")
