#!/usr/bin/env python3
"""Render figures from the fixed-epoch exports and archived pair contrasts."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cairosvg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

INK = "#17242C"
GRAY = "#56636B"
LINE = "#D5DDE1"
TEAL = "#006F6B"
TAN = "#9E4F18"
BLUE = "#3565A0"
NEG = "#477DB3"
POS = "#DC8A63"
PAPER = "#FFFFFF"
STYLE = {"font.family":"sans-serif", "font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
         "font.size":9.5,"axes.labelsize":10,"xtick.labelsize":9,"ytick.labelsize":9,
         "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
         "axes.edgecolor":INK,"axes.linewidth":.7,"pdf.fonttype":42,"ps.fonttype":42,
         "svg.fonttype":"path","axes.unicode_minus":True}
plt.rcParams.update(STYLE)
CMAP = LinearSegmentedColormap.from_list("signed_ig",[NEG,"#FAFAFA",POS])
SVG = "{http://www.w3.org/2000/svg}"
MILLIMETERS = 25.4


def canvas(height):
    return plt.figure(figsize=(174/MILLIMETERS,height/MILLIMETERS), facecolor=PAPER)


def panel(ax, letter, title=None, x=0, y=1.035):
    ax.text(x,y,letter,transform=ax.transAxes,weight="bold",fontsize=12,
            ha="left",va="bottom",clip_on=False)
    if title:
        ax.text(x+.075,y+.006,title,transform=ax.transAxes,weight="bold",fontsize=10,
                ha="left",va="bottom",clip_on=False)


def clean(ax, grid=None):
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(length=3,width=.7)
    if grid:
        ax.grid(axis=grid,color=LINE,lw=.6)
        ax.set_axisbelow(True)


def render(fig, out, name, overlays=(), supplementary=False):
    svg = out / f"{name}.svg"
    pdf = out / f"{name}.pdf"
    for path in (svg,pdf):
        if path.exists():
            raise FileExistsError(path)
    fig.savefig(svg, metadata={"Date":None})
    if overlays:
        ET.register_namespace("",SVG[1:-1])
        ET.register_namespace("xlink","http://www.w3.org/1999/xlink")
        tree = ET.parse(svg)
        root = tree.getroot()
        width, height = map(float, root.get("viewBox").split()[2:])
        for area, data in overlays:
            left,bottom,w,h = area
            molecule = ET.fromstring(data)
            molecule.attrib.update(x=f"{left*width:.4f}",y=f"{(1-bottom-h)*height:.4f}",
                                   width=f"{w*width:.4f}",height=f"{h*height:.4f}")
            root.append(molecule)
        tree.write(svg,encoding="utf-8",xml_declaration=True)
        cairosvg.svg2pdf(url=str(svg),write_to=str(pdf))
        if not supplementary:
            subprocess.run(["gs","-q","-dBATCH","-dNOPAUSE","-dSAFER","-sDEVICE=eps2write",
                            "-dNoOutputFonts","-dUseCropBox",f"-sOutputFile={out / (name+'.eps')}",str(pdf)],check=True)
    else:
        fig.savefig(pdf,metadata={"CreationDate":None})
        if not supplementary:
            fig.savefig(out / f"{name}.eps")
    plt.close(fig)


def workflow(out, p):
    fig = canvas(100)
    ax = fig.add_axes([.025,.045,.95,.91])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")

    def box(x,y,w,h,headline,body,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008,rounding_size=0.012",
                                   facecolor=fill,edgecolor="#9CAEB5",linewidth=.8))
        ax.text(x+.018,y+h-.036,headline,fontsize=10.2,weight="bold",va="top")
        ax.text(x+.018,y+h-.112,body,fontsize=9.3,va="top",linespacing=1.35)

    def arrow(start,end):
        ax.annotate("",xy=end,xytext=start,
                    arrowprops=dict(arrowstyle="-|>",color=GRAY,lw=1,mutation_scale=11,shrinkA=0,shrinkB=0))

    n = len(p)
    pos = int(p.label.sum())
    box(.02,.61,.275,.28,"Molecular dataset",f"ChemTastesDB full primary\n{n:,} structures\n{pos:,} umami / {n-pos:,} non-umami","#F1F5F5")
    box(.36,.61,.275,.28,"Scaffold split","Five existing folds\nFour training folds\nOne held-out fold","#F1F5F5")
    box(.70,.61,.275,.28,"Fixed model inference","Epoch 100 in each fold\nHeld-out predictions\nand node-feature IG","#EDF5F2")
    arrow((.306,.745),(.347,.745))
    arrow((.646,.745),(.687,.745))
    box(.09,.10,.365,.23,"Carboxylic-acid analysis","Aggregate IG by molecule\nCompare local environments","#F1F5F5")
    box(.545,.10,.365,.23,"Structural pair analysis","Use 31 existing MCS mappings\nCompare historical and fixed IG","#F1F5F5")
    ax.plot([.835,.835,.275],[.595,.44,.44],color=GRAY,lw=1)
    arrow((.275,.44),(.275,.35))
    arrow((.728,.44),(.728,.35))
    render(fig,out,"Fig1")


def performance(out, p, saved_metrics):
    fig = canvas(99)
    gs = fig.add_gridspec(1,2,left=.10,right=.978,bottom=.25,top=.84,wspace=.31)
    roc,pr = (fig.add_subplot(gs[0,i]) for i in range(2))
    palettes = [BLUE,TEAL,TAN,"#725887","#3E5B36"]
    patterns = ["solid",(0,(4,2)),(0,(1.2,1.5)),(0,(5,1.5,1,1.5)),(0,(7,2))]
    handles = []
    roc_areas, aps = [], []
    for (fold,d),color,style in zip(p.groupby("fold"),palettes,patterns):
        fpr,tpr,_ = roc_curve(d.label,d.input_probability,drop_intermediate=False)
        pp,rr,_ = precision_recall_curve(d.label,d.input_probability)
        roc_areas.append(roc_auc_score(d.label,d.input_probability))
        aps.append(average_precision_score(d.label,d.input_probability))
        roc.plot(fpr,tpr,color=color,ls=style,lw=1.15)
        pr.step(rr,pp,where="post",color=color,ls=style,lw=1.15)
        handles.append(Line2D([0],[0],color=color,ls=style,lw=1.4,label=f"Fold {fold}"))
    pooled_prevalence = p.label.mean()
    roc.plot([0,1],[0,1],lw=.7,ls="--",c=GRAY,zorder=0)
    pr.axhline(pooled_prevalence,lw=.7,ls="--",c=GRAY,zorder=0)
    for ax, letter, title,x_name,y_name,summary in (
        (roc,"a","ROC","False-positive rate","True-positive rate",f"Mean ROC AUC = {np.mean(roc_areas):.3f}"),
        (pr,"b","Precision–recall","Recall","Precision",f"Mean AP = {np.mean(aps):.3f}"),
    ):
        ax.set(xlabel=x_name,ylabel=y_name,xlim=(0,1.015),ylim=(0,1.025),xticks=np.arange(0,1.01,.2),
               yticks=np.arange(0,1.01,.2))
        clean(ax,"y")
        panel(ax,letter,title,y=1.065)
        box=ax.get_position()
        fig.text(box.x0+box.width/2,.104,summary,ha="center",fontsize=8.7)
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.022),ncol=5,frameon=False,
               columnspacing=1.35,handlelength=2.3)
    y = saved_metrics.set_index("metric").fold_mean
    np.testing.assert_allclose([np.mean(roc_areas),np.mean(aps)],y.loc[["roc_auc","pr_auc"]])
    render(fig,out,"Fig2")


def draw_context(ax):
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    # Explicit two-dimensional formula of the aspartate parent, with both acid groups.
    positions = {"left_oh":(.08,.48),"left_c":(.235,.48),"left_o":(.235,.77),"alpha":(.43,.48),
                 "alpha_n":(.43,.75),"side":(.62,.48),"right_c":(.78,.48),"right_o":(.78,.77),"right_oh":(.94,.48)}
    spans = [(.025,.155,.303,.72,"#E9EFF4"),(.696,.155,.300,.72,"#F1EBF3")]
    for x,y,w,h,color in spans:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.007,rounding_size=0.015",facecolor=color,
                                   edgecolor="none"))
    for a,b in (("left_oh","left_c"),("left_c","alpha"),("alpha","side"),
                ("side","right_c"),("right_c","right_oh"),("alpha","alpha_n")):
        x,y=positions[a]
        u,v=positions[b]
        axial_pad={"left_oh":.044,"left_c":.031,"alpha":.061,"side":.058,"right_c":.034,"right_oh":.044}
        ax.plot([x+axial_pad[a],u-axial_pad[b]] if u>x else [x,u],
                [y,y] if u>x else [y+.056,v-.064],color=INK,lw=1)
    for c,o in (("left_c","left_o"),("right_c","right_o")):
        x,y=positions[c]
        _,v=positions[o]
        for offset in (-.012,.012):
            ax.plot([x+offset]*2,[y+.055,v-.065],color=INK,lw=.85)
    texts = {"left_oh":"HO","left_c":"C","left_o":"O","alpha":r"C$_{\alpha}$H",
             "alpha_n":r"NH$_2$","side":r"CH$_2$","right_c":"C","right_o":"O","right_oh":"OH"}
    for key,label in texts.items():
        ax.text(*positions[key],label,ha="center",va="center",fontsize=9.2)
    ax.text(.177,.253,"α-associated",ha="center",va="center",fontsize=8.8,weight="bold",color=INK)
    ax.text(.85,.253,"Side-chain",ha="center",va="center",fontsize=8.8,weight="bold",color=INK)
    ax.text(.50,.064,"Aspartate parent structure",ha="center",va="center",fontsize=8.8,color=GRAY)


def carboxyl(out, molecules, contexts, comparison):
    fig = canvas(174)
    gs = fig.add_gridspec(2,2,left=.081,right=.98,bottom=.12,top=.915,
                         height_ratios=[1,1.22],hspace=.54,wspace=.28)
    schematic = fig.add_subplot(gs[0,0])
    draw_context(schematic)
    panel(schematic,"a","Local environments",y=1.025)
    ax = fig.add_subplot(gs[0,1])
    colors = [TEAL,TAN]
    mark = ["o","s"]
    for pos,(label,color,marker) in enumerate(zip((1,0),colors,mark)):
        values = molecules.loc[molecules.label.eq(label),"signed_sum"].to_numpy()
        jitter = np.random.default_rng(100+label).uniform(-.15,.15,len(values))
        ax.scatter(pos+jitter,values,s=13 if label else 5,marker=marker,linewidth=0,
                   color=color if label else "#BD9E8C",zorder=2)
        q = np.quantile(values,[.25,.5,.75])
        ax.plot([pos-.24,pos-.24],q[[0,2]],color=INK,lw=1.5,zorder=3)
        ax.plot([pos-.30,pos-.17],[q[1],q[1]],color=INK,lw=2,zorder=3)
    labels = [f"Umami\n$n$ = {int(molecules.label.sum())}",
              f"Non-umami\n$n$ = {int(molecules.label.eq(0).sum())}"]
    ax.set(xlim=(-.43,1.32),xticks=[0,1],xticklabels=labels,ylabel="Carboxylic-acid signed IG")
    ax.axhline(0,c=GRAY,lw=.6)
    clean(ax,"y")
    panel(ax,"b","All carriers",y=1.045)

    # Stage 2 medians and IQRs of per-molecule means within each environment.
    stats = contexts.query("metric == 'signed_sum'").set_index("category")
    order = ["alpha-amino acid-associated","amino-acid side-chain / additional acid",
             "aliphatic dicarboxylic","alpha-hydroxycarboxylic","direct aromatic",
             "other aliphatic","other"]
    names = ["α-amino-acid-associated","Side-chain / additional acid","Aliphatic dicarboxylic",
             "α-hydroxycarboxylic","Direct aromatic","Other aliphatic","Other"]
    grid=fig.add_gridspec(1,2,left=.305,right=.978,bottom=.15,top=.432,width_ratios=[4.3,1.12],wspace=.05)
    ctx=fig.add_subplot(grid[0,0])
    counts=fig.add_subplot(grid[0,1], sharey=ctx)
    counts.axis("off")
    ctx.axvline(0,c=GRAY,lw=.7,zorder=0)
    for i,category in enumerate(order):
        row=stats.loc[category]
        if i%2==0:
            for sub in (ctx,counts):
                sub.axhspan(i-.5,i+.5,color="#F1F5F5",lw=0,zorder=-2)
        for color,marker,dx,key,ncol in zip(colors,mark,(-.16,.16),("umami","non_umami"),("n_umami","n_non_umami")):
            if row[ncol]:
                ctx.plot([row[f"{key}_q25"],row[f"{key}_q75"]],[i+dx]*2,c=color,lw=1.25)
                ctx.scatter(row[f"{key}_median"],i+dx,c=color,marker=marker,s=26,zorder=3,
                            edgecolor="white",linewidth=.4)
        counts.text(.49,i,f"{int(row.n_umami)} / {int(row.n_non_umami)}",ha="center",va="center")
    ctx.set(ylim=(len(order)-.5,-.5),yticks=range(len(order)),yticklabels=names,
            xlabel="Signed IG per carboxylic-acid group")
    ctx.tick_params(axis="y",length=0)
    ctx.spines["left"].set_visible(False)
    clean(ctx,"x")
    counts.text(.49,1.028,"Molecules\nU / non-U",ha="center",va="bottom",transform=counts.transAxes,fontsize=8.8)
    fig.text(.029,.46,"c",weight="bold",fontsize=12)
    fig.text(.055,.462,"Within local environments",weight="bold",fontsize=10)
    handles=[Line2D([0],[0],marker=m,color=c,lw=1.25,label=s,markersize=5)
             for m,c,s in zip(mark,colors,("Umami","Non-umami"))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.56,.023),ncol=2,frameon=False)
    np.testing.assert_allclose(molecules.groupby("label").signed_sum.median().loc[[1,0]],
                               comparison.loc["carboxylic_acid",["umami_signed_median_epoch100","nonumami_signed_median_epoch100"]].astype(float))
    render(fig,out,"Fig3")


def pair_comparison(out, pairs, subsets, examples):
    fig=canvas(180)
    ax=fig.add_axes([.113,.125,.855,.792])
    old="specific_signed_difference_archived"
    new="specific_signed_difference_epoch100"
    for r in pairs.itertuples():
        y=r.pair_id
        a,b=getattr(r,old),getattr(r,new)
        crossed=r.specific_signed_direction_changed
        if y in examples:
            ax.axhspan(y-.5,y+.5,color="#F6EDE5",lw=0,zorder=0)
        color=TAN if crossed else "#8B9AA1"
        ax.plot([a,b],[y,y],ls=(0,(2,1.25)) if crossed else "solid",lw=1.2 if crossed else .8,
                color=color,zorder=2)
        ax.scatter(a,y,s=21,marker="o",facecolor=PAPER,edgecolor=INK,lw=.8,zorder=3)
        ax.scatter(b,y,s=21,marker="D",facecolor=TAN if crossed else TEAL,
                   edgecolor=PAPER,lw=.38,zorder=4)
    ax.axvline(0,color=INK,lw=.85,zorder=1)
    ax.set(ylim=(31.6,.4),yticks=pairs.pair_id, xlim=(-16,28), xticks=[-15,-10,-5,0,5,10,15,20,25],
           ylabel="Pair ID",xlabel="Δ signed IG of MCS-external regions (umami − non-umami)")
    ax.tick_params(axis="y",length=0,labelsize=8.1)
    for tick in ax.get_yticklabels():
        if int(tick.get_text()) in examples:
            tick.set_weight("bold")
    clean(ax,"x")
    ax.spines["left"].set_visible(False)
    a,b=(int(pairs[k].gt(0).sum()) for k in (old,new))
    flips=int(pairs.specific_signed_direction_changed.sum())
    real=subsets.query("subset == 'all_pairs' and metric == 'specific_signed_sum'").set_index("checkpoint")
    assert (a,b)==tuple(real.loc[["archived","epoch100"],"n_umami_higher"])
    ax.text(0,1.032,f"Δ > 0    Historical: {a}/{len(pairs)}    Epoch 100: {b}/{len(pairs)}    Sign reversals: {flips}",
            transform=ax.transAxes,ha="left",va="bottom",weight="bold",fontsize=10)
    fig.legend(handles=[
        Line2D([0],[0],marker="o",markerfacecolor=PAPER,markeredgecolor=INK,ls="none",label="Historical",markersize=5),
        Line2D([0],[0],marker="D",color=TEAL,ls="none",label="Epoch 100",markersize=4.8),
        Line2D([0],[0],color=TAN,ls=(0,(2,1.25)),lw=1.3,label="Sign reversal"),
    ],loc="lower center",bbox_to_anchor=(.54,.019),ncol=3,frameon=False)
    render(fig,out,"Fig4")


def draw_ig_svg(molecule, atom_rows, scale):
    mol=Chem.MolFromSmiles(molecule)
    order=atom_rows.sort_values("atom_index")
    if mol is None or list(order.atom_index)!=list(range(mol.GetNumAtoms())):
        raise ValueError("Stored atom indices do not cover the drawing SMILES")
    if [a.GetSymbol() for a in mol.GetAtoms()]!=list(order.atom_symbol):
        raise ValueError("Stored atom identities and RDKit drawing SMILES disagree")
    rdDepictor.Compute2DCoords(mol,canonOrient=True)
    drawer=rdMolDraw2D.MolDraw2DSVG(320,133)
    opts=drawer.drawOptions()
    opts.clearBackground=False
    opts.useBWAtomPalette()
    opts.atomHighlightsAreCircles=True
    opts.fixedFontSize=19
    opts.fixedBondLength=40
    opts.bondLineWidth=1.5
    opts.padding=.09
    scale_value=Normalize(-scale,scale)
    colors={r.atom_index:CMAP(scale_value(r.signed_ig_epoch100))[:3] for r in order.itertuples()}
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,mol,highlightAtoms=list(colors),highlightBonds=[],
        highlightAtomColors=colors,highlightAtomRadii={i:.33 for i in colors})
    coord={i:drawer.GetDrawCoords(int(i)) for i in colors}
    lengths=[np.hypot(coord[b.GetBeginAtomIdx()].x-coord[b.GetEndAtomIdx()].x,
                      coord[b.GetBeginAtomIdx()].y-coord[b.GetEndAtomIdx()].y) for b in mol.GetBonds()]
    radius=float(np.median(lengths))*.365
    outlines="".join(f'<circle cx="{coord[i].x:.3f}" cy="{coord[i].y:.3f}" r="{radius:.3f}" '
                     f'fill="none" stroke="{INK}" stroke-width="1.45" stroke-dasharray="2.8 2.25"/>'
                     for i in order.loc[order.mcs_region.eq("specific"),"atom_index"])
    drawer.FinishDrawing()
    return drawer.GetDrawingText().replace("</svg>",outlines+"\n</svg>")


def map_values(out, rows, atom_rows, fixed_atoms, name, supplementary=False):
    picked=atom_rows[atom_rows.pair_id.isin(rows.pair_id)]
    scale=int(np.ceil(picked.signed_ig_epoch100.abs().max()))
    fig=canvas(150)
    payload=[]
    map_records=[]
    display_names={
        "Monosodium L-aspartate":"L-Aspartate parent",
        "Adenosine 5'-monophosphate":"AMP",
    }
    for j,(label,r) in enumerate(zip("ab",rows.itertuples(index=False))):
        top=.948-j*.397
        fig.text(.043,top,label,fontsize=12,weight="bold",va="top")
        fig.text(.080,top,f"Pair {r.pair_id}",fontsize=10.6,weight="bold",va="top")
        fig.text(.957,top,f"Δ  {r.specific_signed_difference_archived:+.2f}  →  {r.specific_signed_difference_epoch100:+.2f}",
                 fontsize=10.5,weight="bold",ha="right",va="top")
        fig.text(.957,top-.047,"Historical → epoch 100",fontsize=8.5,color=GRAY,ha="right",va="top")
        for role,x,origin,role_title in (
            ("umami",.022,"positive_name","Umami label"),("nonumami",.519,"negative_name","Non-umami label")
        ):
            d=picked[(picked.pair_id==r.pair_id)&(picked.pair_role==role)].sort_values("atom_index")
            key=int(getattr(r,f"{role}_dataset_id"))
            structure=getattr(r,f"{role}_model_smiles")
            stored=fixed_atoms[fixed_atoms.dataset_id.eq(key)].sort_values("atom_index")
            if not stored.smiles.eq(structure).all() or not np.array_equal(stored.atom_index,d.atom_index):
                raise ValueError(f"Pair {r.pair_id} and atom master mismatch")
            np.testing.assert_allclose(stored.signed_ig,d.signed_ig_epoch100,rtol=1e-12,atol=1e-12)
            specific=d.mcs_region.eq("specific")
            value=d.loc[specific,"signed_ig_epoch100"].sum()
            np.testing.assert_allclose(value,getattr(r,f"{role}_specific_signed_sum_epoch100"),atol=1e-10)
            title=getattr(r,origin)
            fig.text(x+.222,top-.097,display_names.get(title,title),
                     ha="center",va="top",fontsize=10.2,weight="bold")
            fig.text(x+.222,top-.126,role_title,ha="center",va="top",fontsize=8.5,color=GRAY)
            # Dimensions agree with RDKit's aspect ratio. The SVG overlays stay vector.
            payload.append(([x+.007,top-.347,.458,.187],draw_ig_svg(structure,d,scale)))
            fig.text(x+.222,top-.353,f"MCS-external sum  {value:+.2f}    ({int(specific.sum())} {'atom' if specific.sum()==1 else 'atoms'})",
                     ha="center",va="top",fontsize=8.8)
            for atom in d.itertuples():
                map_records.append(dict(figure=name,pair_id=r.pair_id,pair_role=role,compound_name=title,
                                        standardized_smiles=structure,dataset_id=key,atom_index=atom.atom_index,
                                        atom_symbol=atom.atom_symbol,mcs_region=atom.mcs_region,
                                        signed_ig_epoch100=atom.signed_ig_epoch100,scale_abs_limit=scale))
        if j==0:
            fig.add_artist(Line2D([.045,.955],[.566,.566],transform=fig.transFigure,color=LINE,lw=.75))
    legend=fig.add_axes([.090,.05,.43,.027])
    for j in range(64):
        legend.add_patch(Rectangle((j/64,0),1/64+.0004,1,facecolor=CMAP((j+.5)/64),edgecolor="none"))
    legend.set(xticks=[0,.5,1],xticklabels=[f"−{scale}","0",f"+{scale}"],yticks=[],xlim=(0,1),ylim=(0,1))
    legend.tick_params(axis="x",length=2,pad=1.8,labelsize=8.5)
    fig.text(.087,.092,"Atom signed IG (epoch 100)",fontsize=9.1)
    width,height=fig.get_size_inches()
    fig.add_artist(Ellipse((.610,.0605),.019,.019*width/height,transform=fig.transFigure,
                           fill=False,edgecolor=INK,linestyle=(0,(1.7,1.3)),lw=.9))
    fig.text(.635,.0605,"Dashed ring: MCS-external atom",va="center",fontsize=8.8)
    render(fig,out,name,payload,supplementary=supplementary)
    return map_records


def groups_figure(out, g):
    items={"carboxylic_acid":"Carboxylic acid","primary_amine":"Primary amine","carbonyl":"Carbonyl",
           "aromatic_ring_atom":"Aromatic-ring atom","heteroaromatic_atom":"Heteroaromatic atom",
           "hydroxyl":"Hydroxyl","ether":"Ether"}
    table=g.loc[list(items)]
    fig=canvas(93)
    gs=fig.add_gridspec(1,2,left=.255,right=.968,bottom=.233,top=.828,wspace=.43)
    prev=fig.add_subplot(gs[0,0])
    effect=fig.add_subplot(gs[0,1],sharey=prev)
    y=np.arange(len(items))
    prev.plot(table.umami_prevalence*100,y,"o",color=TEAL,ms=5,label="Umami")
    prev.plot(table.nonumami_prevalence*100,y,"s",color=TAN,ms=5,label="Non-umami")
    for j,(a,b) in enumerate(zip(table.umami_prevalence,table.nonumami_prevalence)):
        prev.plot([a*100,b*100],[j,j],color=GRAY,lw=.65,zorder=0)
    prev.set(yticks=y,yticklabels=list(items.values()),xlabel="Molecules with group (%)",
             xlim=(0,100),ylim=(len(items)-.5,-.5))
    plt.setp(effect.get_yticklabels(),visible=False)
    effect.axvline(0,c=GRAY,lw=.7)
    effect.scatter(table.signed_cliffs_delta_epoch100,y,color=BLUE,marker="D",s=22)
    lo,hi=table.signed_cliffs_delta_epoch100.min(),table.signed_cliffs_delta_epoch100.max()
    effect.set(xlim=(min(-.3,lo-.09),max(.5,hi+.09)),xlabel="Cliff’s δ for signed IG")
    for ax,letter,title in ((prev,"a","Prevalence"),(effect,"b","IG effect size")):
        clean(ax,"x")
        ax.tick_params(axis="y",length=0)
        panel(ax,letter,title,x=-.07,y=1.062)
    fig.legend(*prev.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.54,.006),
               ncol=2,frameon=False,handletextpad=.2)
    render(fig,out,"Supplementary_Figure_S1",supplementary=True)


def inputs(root, out):
    base=root/"results/full_primary_analysis"
    fixed=base/"epoch100_fixed"
    stages=base/"structural_analysis"
    paths={
        "prediction":fixed/"epoch100_oof_predictions.csv",
        "metric":fixed/"prediction_metrics_fold_mean.csv",
        "groups":fixed/"functional_group_comparison.csv",
        "pairs_subset":fixed/"matched_pair_subset_comparison.csv",
        "atom_master":fixed/"epoch100_oof_atom_ig.csv",
        "acid":stages/"02_carboxylic_acid_molecule_summary.csv",
        "contexts":stages/"02_carboxylic_acid_context_statistics.csv",
        "pairs":stages/"03_pair_structural_annotation.csv",
        "pair_atoms":stages/"03_pair_atom_level_ig.csv",
    }
    records=[]
    for key, path in paths.items():
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda:stream.read(1<<20),b""):
                digest.update(block)
        records.append(dict(role=key,path=str(path.relative_to(root)),sha256=digest.hexdigest()))
    pd.DataFrame(records).to_csv(out/"figure_input_manifest.csv",index=False)
    return {k:pd.read_csv(p,usecols=["dataset_id","atom_index","smiles","signed_ig"] if k=="atom_master" else None)
            for k,p in paths.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        parser.error("--out must be an empty directory")
    d=inputs(args.project.resolve(),out)
    prediction=d["prediction"]
    assert len(prediction)==2394 and prediction.label.sum()==74 and prediction.fold.nunique()==5
    assert len(d["pairs"])==31 and len(d["atom_master"])==57021
    groups=d["groups"].set_index("functional_group")
    pairs=d["pairs"].sort_values("pair_id")
    historical="specific_signed_difference_archived"
    new="specific_signed_difference_epoch100"
    pos_neg=pairs[pairs[historical].gt(0)&pairs[new].lt(0)].sort_values(new).iloc[0].pair_id
    neg_pos=pairs[pairs[historical].lt(0)&pairs[new].gt(0)].sort_values(new,ascending=False).iloc[0].pair_id
    examples=[int(pos_neg),int(neg_pos)]
    workflow(out,prediction)
    performance(out,prediction,d["metric"].query("checkpoint == 'epoch100'"))
    carboxyl(out,d["acid"],d["contexts"],groups)
    pair_comparison(out,pairs,d["pairs_subset"],examples)
    shown=map_values(out,pairs.set_index("pair_id",drop=False).loc[examples],d["pair_atoms"],d["atom_master"],"Fig5")
    groups_figure(out,groups)
    shown+=map_values(out,pairs[pairs.pair_id.isin([1,11])],d["pair_atoms"],d["atom_master"],"Supplementary_Figure_S2",supplementary=True)
    pd.DataFrame(shown).to_csv(out/"displayed_atom_ig.csv",index=False)


if __name__=="__main__":
    main()
