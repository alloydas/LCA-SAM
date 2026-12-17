"""
visualize_lsa.py  —  white background edition
"""
from __future__ import annotations
import argparse, random, sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

CUR = Path(__file__).resolve().parent
sys.path.append(str(CUR))
from segment_anything import sam_model_registry
from sam_lsa_patch import patch_sam_image_encoder_with_lsa
from dataset.build_loader_split import build_pair_loader

_GT_COLOR   = np.array([0.20, 0.80, 0.40, 0.55])
_BASE_COLOR = np.array([0.95, 0.25, 0.20, 0.55])
_LSA_COLOR  = np.array([0.15, 0.55, 0.95, 0.55])
_WIN_COLOR  = np.array([0.10, 0.90, 0.30, 0.70])
_FAIL_COLOR = np.array([0.95, 0.20, 0.10, 0.70])
_DIFF_CMAP  = LinearSegmentedColormap.from_list(
    "lsa_diff", [(0.0,"#e32f2f"),(0.5,"#f5f5f5"),(1.0,"#2a7de1")])

def resize_masks_to_256(masks):
    return F.interpolate(masks.unsqueeze(1), size=(256,256), mode="nearest")

def sample_prompt_from_mask(mask_2d):
    H,W = mask_2d.shape; ys,xs = torch.where(mask_2d>0.5)
    if ys.numel()==0:
        return (torch.tensor([[W/2.,H/2.]],dtype=torch.float32),
                torch.tensor([0],dtype=torch.int64),
                torch.tensor([[0.,0.,0.,0.]],dtype=torch.float32))
    idx = random.randrange(ys.numel())
    pt  = torch.tensor([[xs[idx].float(),ys[idx].float()]],dtype=torch.float32)
    lab = torch.tensor([1],dtype=torch.int64)
    box = torch.tensor([[xs.min().float(),ys.min().float(),
                         xs.max().float(),ys.max().float()]],dtype=torch.float32)
    return pt,lab,box

def sam_preprocess_torch(images,img_size=1024):
    assert images.ndim==4 and images.shape[1]==3
    if images.max()>1.5: images=images/255.0
    _,_,H,W=images.shape; scale=img_size/float(max(H,W))
    nh,nw=int(round(H*scale)),int(round(W*scale))
    resized=F.interpolate(images,size=(nh,nw),mode="bilinear",align_corners=False)
    padded=F.pad(resized,(0,img_size-nw,0,img_size-nh))
    mean=torch.tensor([123.675,116.28,103.53],device=images.device).view(1,3,1,1)/255.
    std=torch.tensor([58.395,57.12,57.375],device=images.device).view(1,3,1,1)/255.
    return (padded-mean)/std

@torch.no_grad()
def encode_image(sam,image_3hw,img_size=1024):
    return sam.image_encoder(sam_preprocess_torch(image_3hw.unsqueeze(0),img_size))

@torch.no_grad()
def decode_single(sam,image_emb,pt256,lab,box256,use_neg=True,prompt_size=256):
    # prompt_size is the side of the mask pt256/box256 were sampled from; see
    # vis_lsa.decode_single for why scaling by img_size/256 was wrong at 512.
    device=image_emb.device; img_size=sam.image_encoder.img_size
    scale=float(img_size)/float(prompt_size)
    pts=(pt256*scale).to(device).unsqueeze(0); labs=lab.to(device).unsqueeze(0)
    if use_neg and box256.sum()>0:
        x1,y1,x2,y2=box256[0].tolist(); cx,cy=(x1+x2)/2.,(y1+y2)/2.
        hi=float(prompt_size-1)
        corners=torch.tensor([[0.,0.],[hi,0.],[0.,hi],[hi,hi]])
        d2=(corners[:,0]-cx)**2+(corners[:,1]-cy)**2
        neg=(corners[d2.argmax()]*scale).to(device).view(1,1,2)
        pts=torch.cat([pts,neg],dim=1)
        labs=torch.cat([labs,torch.zeros(1,1,dtype=torch.int64,device=device)],dim=1)
    scaled_box=(box256*scale).to(device).unsqueeze(0)
    sparse,dense=sam.prompt_encoder(points=(pts,labs),boxes=scaled_box,masks=None)
    low_res_masks,iou_preds=sam.mask_decoder(
        image_embeddings=image_emb,image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,dense_prompt_embeddings=dense,multimask_output=True)
    best=iou_preds.argmax(dim=1).item()
    return low_res_masks[:,best:best+1],iou_preds[0,best].item()

def compute_iou(pred,gt,thresh=0.5):
    pred=(pred.squeeze()>thresh); gt=(gt.squeeze()>0.5)
    inter=(pred&gt).sum().item(); union=(pred|gt).sum().item()
    if union==0: return 1.0 if inter==0 else 0.0
    return inter/union

def unnorm_image(t):
    if t.ndim==3 and t.shape[0]==3: t=t.permute(1,2,0)
    img=t.cpu().float().numpy()
    if img.max()<=1.5: img=np.clip(img,0.,1.)
    else: img=np.clip(img/255.,0.,1.)
    return (img*255).astype(np.uint8)

def _overlay(ax,image_hw3,mask_hw,color):
    ax.imshow(image_hw3)
    rgba=np.zeros((*mask_hw.shape,4),dtype=np.float32)
    rgba[mask_hw>0.5]=color; ax.imshow(rgba,interpolation="nearest")

def _contour(ax,mask_hw,color,lw=1.5):
    ax.contour(mask_hw,levels=[0.5],colors=[color],linewidths=[lw])

def _draw_bbox(ax,bbox,color="#e6a817",lw=1.8,label=""):
    if bbox is None: return
    x,y,w,h=bbox
    rect=plt.Rectangle((x,y),w,h,linewidth=lw,edgecolor=color,facecolor="none",linestyle="--")
    ax.add_patch(rect)
    if label:
        ax.text(x+2,y-4,label,color=color,fontsize=7,fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.15",fc="white",alpha=0.85))

# ── render_comparison_figure ─────────────────────────────────────────────────

def render_comparison_figure(image_hw3,gt_hw,base_hw,lsa_hw,base_iou,lsa_iou,
                              base_conf,lsa_conf,bbox=None,category="",title="",save_path=None):
    fig,axes=plt.subplots(1,4,figsize=(18,4.5),gridspec_kw={"wspace":0.04})
    fig.patch.set_facecolor("white")

    ax=axes[0]; ax.imshow(image_hw3); _contour(ax,gt_hw,"#33aa66",lw=2.0)
    _draw_bbox(ax,bbox); ax.set_title("Input  +  GT contour",color="#111111",fontsize=9,pad=4)

    ax=axes[1]; _overlay(ax,image_hw3,base_hw,_BASE_COLOR); _contour(ax,gt_hw,"#33aa66",lw=1.2)
    _draw_bbox(ax,bbox)
    ax.set_title(f"Baseline  IoU={base_iou:.3f}  conf={base_conf:.2f}",color="#c0392b",fontsize=9,pad=4)

    ax=axes[2]; _overlay(ax,image_hw3,lsa_hw,_LSA_COLOR); _contour(ax,gt_hw,"#33aa66",lw=1.2)
    _draw_bbox(ax,bbox)
    ax.set_title(f"LCA  IoU={lsa_iou:.3f}  conf={lsa_conf:.2f}",color="#1f6fbf",fontsize=9,pad=4)

    ax=axes[3]
    diff=lsa_hw.astype(np.float32)-base_hw.astype(np.float32)
    im=ax.imshow(diff,cmap=_DIFF_CMAP,vmin=-1,vmax=1)
    _contour(ax,gt_hw,"#33aa66",lw=1.2); _draw_bbox(ax,bbox)
    ax.set_title("LCA \u2212 Baseline",color="#111111",fontsize=9,pad=4)
    div=make_axes_locatable(ax); cax=div.append_axes("right",size="4%",pad=0.04)
    cb=fig.colorbar(im,cax=cax)
    cb.ax.tick_params(labelsize=7,colors="#333333"); cb.outline.set_edgecolor("#cccccc")
    axes[3].legend(handles=[
        mpatches.Patch(color=_WIN_COLOR[:3],label="LCA only (gain)"),
        mpatches.Patch(color=_FAIL_COLOR[:3],label="Baseline only (loss)"),
        mpatches.Patch(color=_GT_COLOR[:3],label="GT contour"),
    ],loc="lower right",fontsize=7,facecolor="white",edgecolor="#cccccc",
       labelcolor="#111111",framealpha=0.9)

    for ax in axes:
        ax.axis("off")
        for sp in ax.spines.values(): sp.set_visible(False)

    delta=lsa_iou-base_iou; sign="+" if delta>=0 else ""
    sup=f"  \u0394IoU={sign}{delta:.3f}" if title else f"\u0394IoU={sign}{delta:.3f}"
    fig.suptitle((title+sup).strip(),color="#111111",fontsize=11,y=1.01,fontfamily="monospace")
    plt.tight_layout(pad=0.3)
    if save_path is not None:
        save_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(save_path,dpi=130,bbox_inches="tight",facecolor="white")
    return fig

# ── render_summary_grid ───────────────────────────────────────────────────────

def render_summary_grid(cases,save_path=None,top_n=16):
    cases=sorted(cases,key=lambda c:c["delta_iou"],reverse=True)[:top_n]; n=len(cases)
    if n==0:
        fig,ax=plt.subplots(1,1,figsize=(6,3))
        ax.text(0.5,0.5,"No qualifying cases found",ha="center",va="center",color="#111111",fontsize=12)
        ax.set_facecolor("white"); fig.patch.set_facecolor("white")
        if save_path: fig.savefig(save_path,dpi=110,bbox_inches="tight",facecolor="white")
        return fig

    COLS,ROWS,CELL=4,4,3.6
    fig,axes=plt.subplots(ROWS,COLS,figsize=(COLS*CELL,ROWS*CELL),
                          gridspec_kw={"wspace":0.06,"hspace":0.18})
    fig.patch.set_facecolor("white")
    BG="#f0f0f0"

    def _grey(img): return 0.299*img[...,0]+0.587*img[...,1]+0.114*img[...,2]
    def _bbox_crop(mask,pad=8):
        rows=np.any(mask>0.5,axis=1); cols=np.any(mask>0.5,axis=0)
        if not rows.any(): return 0,0,mask.shape[0],mask.shape[1]
        r0,r1=np.where(rows)[0][[0,-1]]; c0,c1=np.where(cols)[0][[0,-1]]
        H,W=mask.shape
        return max(0,r0-pad),max(0,c0-pad),min(H,r1+pad),min(W,c1+pad)
    def _badge(ax,text,color):
        ax.text(0.03,0.97,text,transform=ax.transAxes,fontsize=7.5,color="#111111",
                fontfamily="monospace",va="top",ha="left",
                bbox=dict(boxstyle="round,pad=0.22",fc=color,ec="#cccccc",alpha=0.88))
    def _title(ax,text,color="#333333"):
        ax.set_title(text,color=color,fontsize=7.5,pad=3,fontfamily="monospace")

    def s0(ax,c):
        ax.imshow(c["image"])
        _contour(ax,c["gt"],"#33aa66",lw=2.0); _contour(ax,c["base_pred"],"#cc3333",lw=1.3)
        _contour(ax,c["lsa_pred"],"#2266cc",lw=1.3)
        _badge(ax,f"\u0394{c['delta_iou']:+.2f}","#d4f0e0"); _title(ax,"GT(green)  Base(red)  LCA(blue)")
    def s1(ax,c):
        img=c["image"]; H,W=img.shape[:2]
        bh=c["base_pred"].copy(); bh[:,W//2:]=0; lh=c["lsa_pred"].copy(); lh[:,:W//2]=0
        r1=np.zeros((*c["gt"].shape,4),np.float32); r2=np.zeros((*c["gt"].shape,4),np.float32)
        r1[bh>0.5]=[*_BASE_COLOR[:3],0.55]; r2[lh>0.5]=[*_LSA_COLOR[:3],0.55]
        ax.imshow(img); ax.imshow(r1); ax.imshow(r2)
        ax.axvline(W//2,color="#888888",lw=1.0,ls="--",alpha=0.7)
        _badge(ax,f"base={c['base_iou']:.2f}|lsa={c['lsa_iou']:.2f}","#e8e8f0")
        _title(ax,"Left=Baseline  Right=LCA")
    def s2(ax,c):
        ax.imshow(_grey(c["image"]),cmap="gray",vmin=0,vmax=255)
        diff=c["lsa_pred"].astype(np.float32)-c["base_pred"].astype(np.float32)
        ax.imshow(diff,cmap=_DIFF_CMAP,vmin=-1,vmax=1,alpha=0.72)
        _contour(ax,c["gt"],"#33aa66",lw=1.5)
        _badge(ax,f"\u0394{c['delta_iou']:+.2f}","#d0e4f5"); _title(ax,"Diff heatmap (blue=LCA gain)")
    def s3(ax,c):
        img=c["image"]; H,W=img.shape[:2]; ax.imshow(img)
        for rs,cs,pred,col in [(slice(0,H//2),slice(0,W//2),c["base_pred"],_BASE_COLOR),
                                (slice(0,H//2),slice(W//2,W),c["lsa_pred"],_LSA_COLOR),
                                (slice(H//2,H),slice(0,W//2),c["lsa_pred"],_LSA_COLOR),
                                (slice(H//2,H),slice(W//2,W),c["base_pred"],_BASE_COLOR)]:
            rgba=np.zeros((H,W,4),np.float32); rgba[rs,cs][pred[rs,cs]>0.5]=col; ax.imshow(rgba)
        ax.axhline(H//2,color="#888888",lw=0.8,alpha=0.6); ax.axvline(W//2,color="#888888",lw=0.8,alpha=0.6)
        _badge(ax,"B L\nL B","#eeeeee"); _title(ax,"Checker: B=Baseline  L=LCA")
    def s4(ax,c):
        gt=c["gt"]; r0,c0_,r1_,c1_=_bbox_crop(gt)
        ic=c["image"][r0:r1_,c0_:c1_]; bc=c["base_pred"][r0:r1_,c0_:c1_]
        lc=c["lsa_pred"][r0:r1_,c0_:c1_]; gtc=gt[r0:r1_,c0_:c1_]
        H,W=ic.shape[:2]; canvas=np.concatenate([ic,ic],axis=1); ax.imshow(canvas)
        br=np.zeros((H,W*2,4),np.float32); lr=np.zeros((H,W*2,4),np.float32)
        br[:,:W][bc>0.5]=_BASE_COLOR; lr[:,W:][lc>0.5]=_LSA_COLOR
        ax.imshow(br); ax.imshow(lr)
        ax.contour(np.concatenate([gtc,gtc],axis=1),levels=[0.5],colors=["#33aa66"],linewidths=[1.3])
        ax.axvline(W,color="#888888",lw=1.0,ls="--",alpha=0.7)
        _badge(ax,"zoomed bbox crop","#eeeeee"); _title(ax,"Crop  Left=Base  Right=LCA")
    def s5(ax,c):
        ax.imshow(c["image"])
        _overlay(ax,c["image"]*0,c["gt"],np.array([0.20,0.85,0.40,0.30]))
        _contour(ax,c["gt"],"#33aa66",lw=1.5); _contour(ax,c["base_pred"],"#cc3333",lw=1.5)
        _contour(ax,c["lsa_pred"],"#2266cc",lw=2.5)
        _badge(ax,f"lsa={c['lsa_iou']:.2f}","#d0e4f5"); _title(ax,"GT fill + Base(red) + LCA(blue bold)")
    def s6(ax,c):
        gtb=c["gt"]>0.5; bb=c["base_pred"]>0.5; H,W=gtb.shape
        rgb=np.zeros((H,W,3),np.float32)
        rgb[gtb&bb]=[0.20,0.85,0.20]; rgb[~gtb&bb]=[0.95,0.20,0.10]
        rgb[gtb&~bb]=[0.95,0.65,0.10]; rgb[~gtb&~bb]=[0.90,0.90,0.90]  # light grey TN
        ax.imshow(rgb); _contour(ax,c["lsa_pred"],"#2266cc",lw=1.5)
        _badge(ax,f"base IoU={c['base_iou']:.2f}","#ffd0d0"); _title(ax,"Base errors + LCA contour(blue)")
    def s7(ax,c):
        gtb=c["gt"]>0.5; lb=c["lsa_pred"]>0.5; H,W=gtb.shape
        rgb=np.zeros((H,W,3),np.float32)
        rgb[gtb&lb]=[0.20,0.85,0.20]; rgb[~gtb&lb]=[0.95,0.20,0.10]
        rgb[gtb&~lb]=[0.95,0.65,0.10]; rgb[~gtb&~lb]=[0.90,0.90,0.90]  # light grey TN
        ax.imshow(rgb); _contour(ax,c["base_pred"],"#cc3333",lw=1.5)
        _badge(ax,f"lsa IoU={c['lsa_iou']:.2f}","#d0f0d0"); _title(ax,"LCA errors + Base contour(red)")
    def s8(ax,c):
        diff=np.abs(c["lsa_pred"].astype(np.float32)-c["base_pred"].astype(np.float32))
        from scipy.ndimage import laplace as _lap
        edge=np.abs(_lap(diff)); edge=edge/(edge.max()+1e-6)
        ax.set_facecolor(BG); ax.imshow(edge,cmap="hot",vmin=0,vmax=0.6)
        _contour(ax,c["gt"],"#33aa66",lw=1.3)
        _badge(ax,f"\u0394{c['delta_iou']:+.2f}","#ffe8cc"); _title(ax,"Edge map of |LCA \u2212 Base|")
    def s9(ax,c):
        H,W=c["gt"].shape; ys,xs=np.mgrid[0:H,0:W]
        dist=np.sqrt(((ys-H/2)/(H/2))**2+((xs-W/2)/(W/2))**2)
        weight=np.clip(1.-dist,0,1)
        blend=weight*c["lsa_pred"]+(1-weight)*c["base_pred"]
        ax.imshow(c["image"]); rgba=np.zeros((H,W,4),np.float32)
        rgba[blend>0.5]=[0.55,0.30,0.90,0.60]; ax.imshow(rgba)
        _contour(ax,c["gt"],"#33aa66",lw=1.5)
        _badge(ax,"radial blend","#ead8f8"); _title(ax,"Radial: LCA(centre) \u2192 Base(edge)")
    def s10(ax,c):
        ax.imshow(_grey(c["image"]),cmap="gray",vmin=0,vmax=255)
        gtb=c["gt"]>0.5; bb=c["base_pred"]>0.5; lb=c["lsa_pred"]>0.5
        H,W=gtb.shape; rgba=np.zeros((H,W,4),np.float32)
        rgba[lb&gtb&~bb]=[1.,0.8,0.,0.8]; rgba[bb&gtb&~lb]=[0.95,0.2,0.1,0.65]
        ax.imshow(rgba); _contour(ax,c["gt"],"#33aa66",lw=1.3)
        _badge(ax,"gold=gain  red=loss","#fff8cc"); _title(ax,"LCA gain(gold) vs loss(red)")
    def s11(ax,c):
        H,W=c["gt"].shape; ax.set_facecolor(BG)
        br=np.zeros((H,W,4),np.float32); lr=np.zeros((H,W,4),np.float32); gr=np.zeros((H,W,4),np.float32)
        br[c["base_pred"]>0.5]=[*_BASE_COLOR[:3],0.45]; lr[c["lsa_pred"]>0.5]=[*_LSA_COLOR[:3],0.45]
        gr[c["gt"]>0.5]=[*_GT_COLOR[:3],0.30]
        bg=np.full((H,W,3),240,dtype=np.uint8)  # light grey background
        ax.imshow(bg); ax.imshow(gr); ax.imshow(br); ax.imshow(lr)
        _badge(ax,"GT(green)  Base(red)  LCA(blue)","#e8e8f0"); _title(ax,"Mask-only overlay (no image)")
    def s12(ax,c):
        ax.imshow(c["image"]); _contour(ax,c["lsa_pred"],"#2266cc",lw=2.5)
        _contour(ax,c["gt"],"#33aa66",lw=1.5)
        ax.text(0.5,0.04,f"\u0394IoU = {c['delta_iou']:+.3f}",transform=ax.transAxes,
                ha="center",va="bottom",fontsize=10,color="#111111",fontfamily="monospace",
                fontweight="bold",bbox=dict(boxstyle="round,pad=0.3",fc="white",alpha=0.92))
        _title(ax,"LCA(blue) vs GT(green) \u2014 minimal")
    def s13(ax,c):
        grey=_grey(c["image"])/255.; rgb=np.stack([grey]*3,axis=-1).copy()
        rgb[...,0]=np.clip(rgb[...,0]+0.5*np.clip(c["base_pred"],0,1),0,1)
        rgb[...,2]=np.clip(rgb[...,2]+0.5*np.clip(c["lsa_pred"],0,1),0,1)
        ax.imshow(rgb); _contour(ax,c["gt"],"#33aa66",lw=1.5)
        _badge(ax,"red=Base  blue=LCA","#e8e8f0"); _title(ax,"False-colour: red=Base  blue=LCA")
    def s14(ax,c):
        ax.imshow(c["image"]); br=np.zeros((*c["gt"].shape,4),np.float32)
        br[c["base_pred"]>0.5]=[0.95,0.25,0.20,0.28]; ax.imshow(br)
        _contour(ax,c["gt"],"#33aa66",lw=2.5); _contour(ax,c["lsa_pred"],"#2266cc",lw=2.0)
        _badge(ax,f"base={c['base_iou']:.2f}  lsa={c['lsa_iou']:.2f}","#e8e8f0")
        _title(ax,"GT(bold green)+LCA(blue)+Base(fill)")
    def s15(ax,c):
        H,W=c["gt"].shape; rgba=np.zeros((H,W,4),np.float32)
        gtb=c["gt"]>0.5; bb=c["base_pred"]>0.5; lb=c["lsa_pred"]>0.5
        rgba[gtb&~bb&~lb]=[0.20,0.85,0.20,0.70]; rgba[bb&~gtb&~lb]=[0.95,0.20,0.10,0.70]
        rgba[lb&~gtb&~bb]=[0.15,0.55,0.95,0.70]; rgba[gtb&bb&~lb]=[0.80,0.80,0.10,0.70]
        rgba[gtb&lb&~bb]=[0.10,0.90,0.80,0.70]; rgba[bb&lb&~gtb]=[0.80,0.20,0.80,0.70]
        rgba[gtb&bb&lb]=[0.30,0.30,0.30,0.85]
        bg=np.full((H,W,3),240,dtype=np.uint8); ax.imshow(bg); ax.imshow(rgba)
        _badge(ax,"Venn: G/B/L/GB/GL/BL/GBL","#e8e8f0"); _title(ax,"Three-way Venn GT/Base/LCA")

    STYLES=[s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15]
    flat=axes.flatten()
    for idx in range(min(16,n)):
        ax=flat[idx]
        try: STYLES[idx%16](ax,cases[idx])
        except Exception as exc:
            ax.set_facecolor(BG)
            ax.text(0.5,0.5,f"render error\n{exc}",ha="center",va="center",
                    color="#cc2222",fontsize=7,transform=ax.transAxes)
        ax.axis("off")
    for idx in range(n,16): flat[idx].set_visible(False)
    fig.suptitle("Baseline fails  \u2192  LCA wins  |  16 visualisation perspectives",
                 color="#111111",fontsize=11,y=1.005,fontfamily="monospace")
    plt.tight_layout(pad=0.4)
    if save_path is not None:
        save_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(save_path,dpi=130,bbox_inches="tight",facecolor="white")
    return fig

# ── scatter / histogram ───────────────────────────────────────────────────────

def render_iou_scatter(cases,save_path=None):
    all_base=np.array([c["base_iou"] for c in cases]); all_lsa=np.array([c["lsa_iou"] for c in cases])
    deltas=all_lsa-all_base
    fig,ax=plt.subplots(figsize=(6,6)); fig.patch.set_facecolor("white"); ax.set_facecolor("#f7f8fc")
    ax.fill_between([0,1],[0,1],[1,1],color="#c6dcf7",alpha=0.45,label=f"LCA wins  (n={int((deltas>0).sum())})")
    ax.fill_between([0,1],[0,0],[0,1],color="#fcd0cc",alpha=0.45,label=f"Baseline wins  (n={int((deltas<=0).sum())})")
    wm=deltas>0
    ax.scatter(all_base[wm],all_lsa[wm],c="#1f6fbf",s=22,alpha=0.70,linewidths=0,zorder=3)
    ax.scatter(all_base[~wm],all_lsa[~wm],c="#c0392b",s=22,alpha=0.70,linewidths=0,zorder=3)
    ax.plot([0,1],[0,1],color="#555555",lw=1.2,ls="--",label="y = x  (equal)",zorder=4)
    ax.axvline(all_base.mean(),color="#c0392b",lw=1.2,ls=":",label=f"Base mean = {all_base.mean():.3f}",zorder=4)
    ax.axhline(all_lsa.mean(),color="#1f6fbf",lw=1.2,ls=":",label=f"LCA mean = {all_lsa.mean():.3f}",zorder=4)
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.set_xlabel("Baseline IoU",color="#111111",fontsize=11); ax.set_ylabel("LCA IoU",color="#111111",fontsize=11)
    ax.set_title("Instance-level IoU: SAM Baseline vs LCA",color="#111111",fontsize=12,pad=10)
    ax.tick_params(colors="#333333",labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor("#cccccc")
    leg=ax.legend(fontsize=8.5,facecolor="white",edgecolor="#cccccc",framealpha=1.0,loc="upper left")
    for t in leg.get_texts(): t.set_color("#111111")
    ax.grid(True,color="#dddddd",lw=0.6,zorder=0); plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(save_path,dpi=150,bbox_inches="tight",facecolor="white")
    return fig

def render_iou_histogram(cases,save_path=None):
    all_base=np.array([c["base_iou"] for c in cases]); all_lsa=np.array([c["lsa_iou"] for c in cases])
    bins=np.linspace(0,1,26)
    fig,ax=plt.subplots(figsize=(7,4)); fig.patch.set_facecolor("white"); ax.set_facecolor("#f7f8fc")
    ax.hist(all_base,bins=bins,color="#c0392b",alpha=0.50,label=f"Baseline    \u03bc = {all_base.mean():.3f}",edgecolor="white",linewidth=0.4)
    ax.hist(all_lsa,bins=bins,color="#1f6fbf",alpha=0.50,label=f"LCA  \u03bc = {all_lsa.mean():.3f}",edgecolor="white",linewidth=0.4)
    ax.axvline(all_base.mean(),color="#c0392b",lw=1.8,ls="--",zorder=5)
    ax.axvline(all_lsa.mean(),color="#1f6fbf",lw=1.8,ls="--",zorder=5)
    ax.set_xlabel("Mask IoU",color="#111111",fontsize=11); ax.set_ylabel("# instances",color="#111111",fontsize=11)
    ax.set_title("IoU Distribution: SAM Baseline vs LCA",color="#111111",fontsize=12,pad=10)
    ax.tick_params(colors="#333333",labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor("#cccccc")
    leg=ax.legend(fontsize=9.5,facecolor="white",edgecolor="#cccccc",framealpha=1.0)
    for t in leg.get_texts(): t.set_color("#111111")
    ax.grid(True,axis="y",color="#dddddd",lw=0.6,zorder=0); ax.set_xlim(0,1); plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(save_path,dpi=150,bbox_inches="tight",facecolor="white")
    return fig

# ── model loading ─────────────────────────────────────────────────────────────

def load_baseline_sam(sam_ckpt_path,device):
    name=Path(sam_ckpt_path).stem.lower()
    key="vit_l" if "vit_l" in name else ("vit_h" if "vit_h" in name else "vit_b")
    print(f"[load] baseline SAM  model_key={key}  ckpt={sam_ckpt_path}")
    sam=sam_model_registry[key](checkpoint=sam_ckpt_path)
    sam.to(device).eval()
    for p in sam.parameters(): p.requires_grad_(False)
    return sam,key

def load_lsa_v3_sam(lsa_ckpt_path,sam_ckpt_path,device):
    blob=torch.load(lsa_ckpt_path,map_location="cpu"); lsa_kwargs=blob.get("lsa_kwargs",{})
    name=Path(sam_ckpt_path).stem.lower()
    key="vit_l" if "vit_l" in name else ("vit_h" if "vit_h" in name else "vit_b")
    sam=sam_model_registry[key](checkpoint=sam_ckpt_path)
    kw={k:v for k,v in lsa_kwargs.items() if k not in ("version","bottleneck")}
    kw.setdefault("se_mid",16); kw.setdefault("dropout",0.0)
    patch_sam_image_encoder_with_lsa(sam.image_encoder,lsa_version="v3",**kw)
    missing,unexpected=sam.load_state_dict(blob["sam_state"],strict=False)
    if missing: print(f"[load] missing ({len(missing)}): {missing[:4]}")
    if unexpected: print(f"[load] unexpected ({len(unexpected)}): {unexpected[:4]}")
    sam.to(device).eval()
    for p in sam.parameters(): p.requires_grad_(False)
    print(f"[load] LCA-V3 ({key})  epoch={blob.get('epoch','?')}  best_iou={blob.get('best_iou',float('nan')):.4f}")
    return sam,key

# ── area visualisations ───────────────────────────────────────────────────────

def render_area_scatter(cases,save_path=None):
    gt_a=np.array([c["gt_area"] for c in cases])*100
    be=np.array([c["base_area_err"] for c in cases])*100
    le=np.array([c["lsa_area_err"] for c in cases])*100
    fig,ax=plt.subplots(figsize=(7,5)); fig.patch.set_facecolor("white"); ax.set_facecolor("#f7f8fc")
    ax.scatter(gt_a,be,c="#c0392b",s=20,alpha=0.55,linewidths=0,label="Baseline",zorder=3)
    ax.scatter(gt_a,le,c="#1f6fbf",s=20,alpha=0.55,linewidths=0,label="LCA",zorder=3)
    ax.axhline(0,color="#333333",lw=1.0,ls="--",zorder=4)
    ax.axhline(be.mean(),color="#c0392b",lw=1.3,ls=":",label=f"Base mean err={be.mean():+.2f}%",zorder=4)
    ax.axhline(le.mean(),color="#1f6fbf",lw=1.3,ls=":",label=f"LCA mean err={le.mean():+.2f}%",zorder=4)
    ax.set_xlabel("GT mask area (% of image)",color="#111111",fontsize=11)
    ax.set_ylabel("Area error (pred\u2212GT) %",color="#111111",fontsize=11)
    ax.set_title("Mask Area Error vs Object Size: Baseline vs LCA",color="#111111",fontsize=12,pad=10)
    ax.tick_params(colors="#333333",labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor("#cccccc")
    ax.grid(True,color="#dddddd",lw=0.6,zorder=0)
    leg=ax.legend(fontsize=9,facecolor="white",edgecolor="#cccccc",framealpha=1.0)
    for t in leg.get_texts(): t.set_color("#111111")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(save_path,dpi=150,bbox_inches="tight",facecolor="white")
    return fig

def render_area_delta_histogram(cases,save_path=None):
    be=np.array([c["base_area_err"] for c in cases])*100
    le=np.array([c["lsa_area_err"] for c in cases])*100
    di=np.array([c["delta_iou"] for c in cases]); ai=np.abs(le)<np.abs(be)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),gridspec_kw={"wspace":0.35})
    fig.patch.set_facecolor("white"); PBG="#f7f8fc"; SC="#cccccc"; GC="#dddddd"
    lim=max(abs(be).max(),abs(le).max())*1.05; bins=np.linspace(-lim,lim,30)
    for i,(data,col,ttl) in enumerate([(be,"#c0392b","Baseline area error"),(le,"#1f6fbf","LCA area error")]):
        ax=axes[i]; ax.set_facecolor(PBG)
        ax.hist(data,bins=bins,color=col,alpha=0.65,edgecolor="white",linewidth=0.4)
        ax.axvline(0,color="#333333",lw=1.0,ls="--"); ax.axvline(data.mean(),color=col,lw=1.8,ls=":",label=f"mean={data.mean():+.2f}%")
        ax.set_xlabel("Area error (%)",color="#111111",fontsize=10)
        if i==0: ax.set_ylabel("# instances",color="#111111",fontsize=10)
        ax.set_title(ttl,color=col,fontsize=11,pad=8); ax.tick_params(colors="#333333",labelsize=8)
        for s in ax.spines.values(): s.set_edgecolor(SC)
        ax.grid(True,axis="y",color=GC,lw=0.6,zorder=0)
        leg=ax.legend(fontsize=8.5,facecolor="white",edgecolor=SC)
        for t in leg.get_texts(): t.set_color("#111111")
    ax=axes[2]; ax.set_facecolor(PBG)
    bd=np.linspace(di.min()-0.01,di.max()+0.01,30)
    ax.hist(di[ai],bins=bd,color="#1f6fbf",alpha=0.65,edgecolor="white",linewidth=0.4,label=f"Area improved (n={ai.sum()})")
    ax.hist(di[~ai],bins=bd,color="#e67e22",alpha=0.65,edgecolor="white",linewidth=0.4,label=f"Area worse/same (n={(~ai).sum()})")
    ax.axvline(0,color="#333333",lw=1.0,ls="--")
    ax.set_xlabel("\u0394IoU (LCA\u2212Baseline)",color="#111111",fontsize=10)
    ax.set_title("IoU gain split by area change",color="#111111",fontsize=11,pad=8)
    ax.tick_params(colors="#333333",labelsize=8)
    for s in ax.spines.values(): s.set_edgecolor(SC)
    ax.grid(True,axis="y",color=GC,lw=0.6,zorder=0)
    leg=ax.legend(fontsize=8.5,facecolor="white",edgecolor=SC)
    for t in leg.get_texts(): t.set_color("#111111")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(save_path,dpi=150,bbox_inches="tight",facecolor="white")
    return fig

def render_area_change_strips(cases,save_path=None,top_n=12):
    cs=sorted(cases,key=lambda c:c["delta_iou"],reverse=True)[:top_n]; n=len(cs)
    if n==0:
        fig,ax=plt.subplots(figsize=(6,3)); ax.text(0.5,0.5,"No cases",ha="center",va="center",fontsize=12)
        if save_path: fig.savefig(save_path,dpi=130,bbox_inches="tight",facecolor="white")
        return fig
    fig=plt.figure(figsize=(max(10,n*1.2),7)); fig.patch.set_facecolor("white")
    gs=fig.add_gridspec(2,n,height_ratios=[1.4,1.0],hspace=0.12,wspace=0.06)
    ia=[fig.add_subplot(gs[0,i]) for i in range(n)]; ba=[fig.add_subplot(gs[1,i]) for i in range(n)]
    bw=0.22; xg=0.; xb=0.28; xl=0.56; xt=[xg+bw/2,xb+bw/2,xl+bw/2]
    GC="#2ecc71"; BC="#c0392b"; LC="#1f6fbf"
    for i,case in enumerate(cs):
        axi=ia[i]; axi.imshow(case["image"])
        axi.contour(case["gt"],levels=[0.5],colors=[GC],linewidths=[1.5])
        axi.contour(case["lsa_pred"],levels=[0.5],colors=[LC],linewidths=[1.2])
        axi.contour(case["base_pred"],levels=[0.5],colors=[BC],linewidths=[1.0])
        axi.set_title(f"\u0394{case['delta_iou']:+.2f}",fontsize=7.5,color="#111111",pad=2); axi.axis("off")
        axb=ba[i]; axb.set_facecolor("#f7f8fc")
        gp=case["gt_area"]*100; bp=case["base_area"]*100; lp=case["lsa_area"]*100
        ym=max(gp,bp,lp)*1.25+0.05
        axb.bar(xg,gp,bw,color=GC,alpha=0.80,zorder=3); axb.bar(xb,bp,bw,color=BC,alpha=0.80,zorder=3)
        axb.bar(xl,lp,bw,color=LC,alpha=0.80,zorder=3)
        for xp,val in [(xg,gp),(xb,bp),(xl,lp)]:
            axb.text(xp+bw/2,val+ym*0.03,f"{val:.1f}",ha="center",va="bottom",fontsize=6.5,color="#222222")
        axb.set_ylim(0,ym); axb.set_xlim(-0.06,xl+bw+0.06)
        axb.set_xticks(xt); axb.set_xticklabels(["GT","Base","LCA"],fontsize=7,color="#333333")
        axb.tick_params(axis="y",labelsize=6.5,colors="#555555")
        for s in axb.spines.values(): s.set_edgecolor("#cccccc")
        axb.yaxis.grid(True,color="#dddddd",lw=0.5,zorder=0)
        if i==0: axb.set_ylabel("Mask area (%)",fontsize=8,color="#111111")
        else: axb.set_yticklabels([])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=GC,label="GT area"),Patch(facecolor=BC,label="Baseline area"),
                        Patch(facecolor=LC,label="LCA area")],
               loc="lower center",ncol=3,fontsize=9,facecolor="white",edgecolor="#cccccc",
               bbox_to_anchor=(0.5,-0.03),framealpha=1.0)
    fig.suptitle(f"Area Change: GT / Baseline / LCA  \u2014  top {n} IoU-gain cases",color="#111111",fontsize=12,y=1.01)
    plt.tight_layout(pad=0.5)
    if save_path:
        save_path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(save_path,dpi=150,bbox_inches="tight",facecolor="white")
    return fig

# ── collect_cases ─────────────────────────────────────────────────────────────

def _poly_to_mask(segmentation,H,W):
    import cv2; mask=np.zeros((H,W),dtype=np.uint8)
    for poly in segmentation:
        if len(poly)<6: continue
        pts=np.array(poly,dtype=np.float32).reshape(-1,2).astype(np.int32)
        cv2.fillPoly(mask,[pts],1)
    return mask.astype(np.float32)

def _load_image_rgb(path):
    import cv2; bgr=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if bgr is None: raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

def _resize_mask(mask_hw,size=256):
    import cv2; return cv2.resize(mask_hw,(size,size),interpolation=cv2.INTER_NEAREST)

@torch.no_grad()
def collect_cases(baseline_sam,lsa_sam,val_root,ann_data,device,
                  max_scenes=None,use_amp=True,min_area_pct=1.0,pred_size=512):
    import cv2
    name_to_id={im["file_name"]:im["id"] for im in ann_data["images"]}
    cat_id_to_name={c["id"]:c["name"] for c in ann_data.get("categories",[])}
    ann_by_img: Dict[int,list]={}
    for ann in ann_data["annotations"]: ann_by_img.setdefault(ann["image_id"],[]).append(ann)
    images_dir=val_root/"images"; scene_folders=sorted([p for p in images_dir.iterdir() if p.is_dir()])
    if max_scenes: scene_folders=scene_folders[:max_scenes]
    img_size=lsa_sam.image_encoder.img_size; all_cases=[]
    for si,folder in enumerate(scene_folders):
        imgs=sorted(folder.glob("*.jpg"))+sorted(folder.glob("*.png"))
        clean=[p for p in imgs if p.stem.lower().startswith("clean")]
        variant=[p for p in imgs if not p.stem.lower().startswith("clean")]
        if not clean: continue
        targets=variant if variant else clean
        for var_path in targets:
            rel=f"{folder.name}/{var_path.name}"; img_id=name_to_id.get(rel)
            if img_id is None:
                cr=f"{folder.name}/{clean[0].name}"; img_id=name_to_id.get(cr)
            if img_id is None: continue
            anns=ann_by_img.get(img_id,[])
            if not anns: continue
            try: img_rgb=_load_image_rgb(var_path)
            except FileNotFoundError as e: print(f"[warn] {e}"); continue
            H,W=img_rgb.shape[:2]
            img_t=torch.from_numpy(img_rgb).permute(2,0,1).float().to(device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                emb_base=encode_image(baseline_sam,img_t,img_size)
                emb_lsa=encode_image(lsa_sam,img_t,img_size)
            for n,ann in enumerate(anns):
                seg=ann.get("segmentation",[])
                if not seg or not isinstance(seg,list): continue
                mo=_poly_to_mask(seg,H,W); ap=mo.sum()/(H*W)*100.
                if mo.sum()==0 or ap<min_area_pct: continue
                m256=_resize_mask(mo,pred_size); mt=torch.from_numpy(m256)
                pt,lab,box=sample_prompt_from_mask(mt)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    bl,bc=decode_single(baseline_sam,emb_base,pt,lab,box,prompt_size=pred_size)
                    ll,lc=decode_single(lsa_sam,emb_lsa,pt,lab,box,prompt_size=pred_size)
                bp=torch.sigmoid(F.interpolate(bl,size=(pred_size,pred_size),mode="bilinear",align_corners=False)[0,0]).cpu().numpy()
                lp=torch.sigmoid(F.interpolate(ll,size=(pred_size,pred_size),mode="bilinear",align_corners=False)[0,0]).cpu().numpy()
                bi=compute_iou(torch.from_numpy(bp),mt); li=compute_iou(torch.from_numpy(lp),mt)
                disp=cv2.resize(img_rgb,(pred_size,pred_size),interpolation=cv2.INTER_LINEAR)
                tpx=float(m256.size); ga=float((m256>0.5).sum())/tpx
                ba_=float((bp>0.5).sum())/tpx; la_=float((lp>0.5).sum())/tpx
                cat_name=cat_id_to_name.get(ann.get("category_id",-1),"?")
                rb=ann.get("bbox",None)
                bbox256=[rb[0]*256./W,rb[1]*256./H,rb[2]*256./W,rb[3]*256./H] if rb else None
                all_cases.append(dict(image=disp,gt=m256,base_pred=bp,lsa_pred=lp,
                    base_iou=bi,lsa_iou=li,delta_iou=li-bi,base_conf=bc,lsa_conf=lc,
                    gt_area=ga,base_area=ba_,lsa_area=la_,base_area_err=ba_-ga,lsa_area_err=la_-ga,
                    scene=folder.name,variant=var_path.name,inst_n=n,bbox=bbox256,category=cat_name))
        if (si+1)%10==0: print(f"[collect] scenes {si+1}/{len(scene_folders)}  instances: {len(all_cases)}")
    return all_cases

def auto_thresholds(all_cases):
    base_ious=np.array([c["base_iou"] for c in all_cases])
    ft=float(np.percentile(base_ious,25)); wt=float(np.percentile(base_ious,50))
    print(f"[thresholds] p25={ft:.3f}  median={wt:.3f}")
    return ft,wt

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out_root",type=str,required=True); ap.add_argument("--sam_ckpt",type=str,required=True)
    ap.add_argument("--lsa_ckpt",type=str,required=True); ap.add_argument("--out_dir",type=str,default="./viz/lca_v3")
    ap.add_argument("--max_figures",type=int,default=20); ap.add_argument("--top_grid",type=int,default=16)
    ap.add_argument("--val_scenes",type=int,default=None); ap.add_argument("--min_area",type=float,default=1.0)
    ap.add_argument("--pred_size",type=int,default=512); ap.add_argument("--no_amp",action="store_true")
    ap.add_argument("--log_wandb",action="store_true"); ap.add_argument("--wandb_project",type=str,default="iclight-sam-lsa")
    ap.add_argument("--wandb_run",type=str,default="lsa_v3_viz")
    args=ap.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp=(not args.no_amp) and torch.cuda.is_available()
    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True,exist_ok=True)

    print("[init] loading baseline SAM ..."); baseline_sam,_=load_baseline_sam(args.sam_ckpt,device)
    print("[init] loading LCA-V3 model ..."); lsa_sam,_=load_lsa_v3_sam(args.lsa_ckpt,args.sam_ckpt,device)

    import json; val_root=Path(args.out_root)/"val"
    ann_path=next((val_root/"annotations").glob("*.json"))
    print(f"[data] {ann_path}")
    with open(ann_path) as f: ann_data=json.load(f)
    print(f"[data] {len(ann_data['images'])} images  {len(ann_data['annotations'])} annotations")

    all_cases=collect_cases(baseline_sam,lsa_sam,val_root=val_root,ann_data=ann_data,device=device,
        max_scenes=args.val_scenes,min_area_pct=args.min_area,pred_size=args.pred_size,use_amp=use_amp)
    print(f"[collect] total instances: {len(all_cases)}")
    if not all_cases: print("[viz] no instances - check path"); return

    ft,wt=auto_thresholds(all_cases)
    cases=[c for c in all_cases if c["base_iou"]<ft and c["lsa_iou"]>=wt]
    print(f"[collect] qualifying: {len(cases)}")

    if args.log_wandb:
        import wandb; wandb.init(project=args.wandb_project,name=args.wandb_run,config=vars(args),tags=["lsa_v3","visualization"])
    wandb_images=[]

    fig_dir=out_dir/"cases"; fig_dir.mkdir(exist_ok=True)
    n_figs=min(len(cases),args.max_figures)
    for i,case in enumerate(sorted(cases,key=lambda c:c["delta_iou"],reverse=True)[:n_figs]):
        title=f"lca_v3  scene={case['scene']}  var={case['variant']}  inst={case['inst_n']}  cat={case['category']}"
        sp=fig_dir/f"case_{i:03d}_delta{case['delta_iou']:.3f}.png"
        fig=render_comparison_figure(image_hw3=case["image"],gt_hw=case["gt"],
            base_hw=case["base_pred"],lsa_hw=case["lsa_pred"],
            base_iou=case["base_iou"],lsa_iou=case["lsa_iou"],
            base_conf=case["base_conf"],lsa_conf=case["lsa_conf"],
            bbox=case.get("bbox"),category=case.get("category",""),title=title,save_path=sp)
        if args.log_wandb:
            import wandb; wandb_images.append(wandb.Image(str(sp),caption=f"\u0394IoU={case['delta_iou']:+.3f}"))
        plt.close(fig)
        if (i+1)%5==0: print(f"  saved {i+1}/{n_figs}")

    gp=out_dir/f"summary_grid_top{args.top_grid}.png"
    fig=render_summary_grid(cases,save_path=gp,top_n=args.top_grid); plt.close(fig)
    fig=render_iou_scatter(all_cases,save_path=out_dir/"iou_scatter.png"); plt.close(fig)
    fig=render_iou_histogram(all_cases,save_path=out_dir/"iou_histogram.png"); plt.close(fig)
    fig=render_area_scatter(all_cases,save_path=out_dir/"area_error_scatter.png"); plt.close(fig)
    fig=render_area_delta_histogram(all_cases,save_path=out_dir/"area_delta_histogram.png"); plt.close(fig)
    fig=render_area_change_strips(cases,save_path=out_dir/"area_change_strips.png",top_n=12); plt.close(fig)

    bi=np.array([c["base_iou"] for c in all_cases]); li=np.array([c["lsa_iou"] for c in all_cases])
    d=li-bi; bae=np.array([c["base_area_err"] for c in all_cases])*100; lae=np.array([c["lsa_area_err"] for c in all_cases])*100
    print("\n\u2550\u2550 Aggregate statistics \u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550")
    print(f"  Total instances    : {len(all_cases)}")
    print(f"  Qualifying cases   : {len(cases)}")
    print(f"  Baseline mIoU      : {bi.mean():.4f} \u00b1{bi.std():.4f}")
    print(f"  LCA mIoU           : {li.mean():.4f} \u00b1{li.std():.4f}")
    print(f"  Mean \u0394IoU          : {d.mean():+.4f}")
    print(f"  LCA wins (\u0394>0)     : {(d>0).sum()} ({100*(d>0).mean():.1f}%)")
    print(f"  Baseline wins (\u0394\u22640)  : {(d<=0).sum()} ({100*(d<=0).mean():.1f}%)")
    print(f"  Base mean area err : {bae.mean():+.2f}% \u00b1{bae.std():.2f}%")
    print(f"  LCA  mean area err : {lae.mean():+.2f}% \u00b1{lae.std():.2f}%")
    print("\u2550"*48+"\n")

    if args.log_wandb:
        import wandb
        wandb.log({"viz/cases":wandb_images,"viz/summary_grid":wandb.Image(str(gp)),
                   "stats/baseline_mIoU":float(bi.mean()),"stats/lsa_mIoU":float(li.mean()),
                   "stats/mean_delta_iou":float(d.mean()),"stats/lsa_win_pct":float((d>0).mean()*100),
                   "stats/n_instances":len(all_cases),"stats/n_qualifying":len(cases)})
        wandb.finish(); print("[wandb] logged")
    print(f"[done] {out_dir}/")

if __name__=="__main__":
    main()