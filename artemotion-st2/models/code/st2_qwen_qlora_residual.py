"""Continue QLoRA training on within-painting vote errors of a fixed teacher."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
from peft import set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from refine import GradedTranslation, image_residual
from st2 import MaskedPaintings, infer_source_counts, simulate, visual_offset
from st2_qwen_qlora import (
    Processor, batch_indices, get_data, image_vectors, load_qwen, masks, update, vote_loss
)


def cosine(x):
    z=x-x.mean(0)
    return z/np.linalg.norm(z,axis=1,keepdims=True).clip(1.e-6)


def similarities(work,ds):
    basefile=work/"artelingo_vision_cache/adapted.npz"
    with np.load(basefile,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["names"],ds.names.to_numpy(dtype=str))
        base=cosine(f["f"].astype(float))
    with np.load(work/"artemis_v2/artemis_visual_features.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["names"],ds.names.to_numpy(dtype=str))
        q=f["Global pair rank"].astype(float)
    r=cosine(q[:,1:])
    a=q[:,0]
    difference=a[:,None]-a[None]
    rank=np.exp(-.5*(difference/max(a.std(),.1))**2)
    return .50*np.exp(.8*(base@base.T-1.))+.30*np.exp(.8*(r@r.T-1.))+.20*rank


def teacher(k,n,idx,query,kernel):
    p=GradedTranslation(k,n,idx)
    level=visual_offset(kernel,idx,p,5.)
    shape=image_residual(kernel,k,n,idx,p,5.)
    return p.posterior(query,level,.90,.65,shape).clip(.015,.985)


def dense_query(ids,source):
    languages=source.shape[-1]
    shape=source.shape[:-1]
    flat=source.reshape(-1,languages)
    picture=np.repeat(ids,shape[1]) if len(shape)==2 else ids
    return MaskedPaintings(picture,flat,np.repeat(np.arange(len(flat)),languages),
                           np.tile(np.arange(languages),len(flat)),None)


class Correction(nn.Module):
    def __init__(self,dim,languages):
        super().__init__()
        self.img=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,104),nn.GELU(),nn.Dropout(.23))
        self.context=nn.Sequential(nn.Linear(3*languages+2,64),nn.GELU(),nn.Dropout(.12))
        self.delta=nn.Sequential(nn.Linear(168,88),nn.GELU(),nn.Linear(88,languages))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self,h,ref,q,mask):
        base=torch.logit(ref)
        error=(q-ref)*mask
        count=mask.sum(-1,keepdim=True).clamp_min(1)
        level=(q*mask).sum(-1,keepdim=True)/count
        panel=self.context(torch.cat((base*.50,mask,error*2.,count/5.,level),dim=-1))
        image=self.img(h.float()).unsqueeze(1).expand(-1,q.shape[1],-1)
        logits=self.delta(torch.cat((image,panel),dim=-1))
        correction=.75*(logits-logits.mean(-1,keepdim=True))
        return base+correction


def train(args,work,ds,model,core,processor,head,fit,kernel,rng,pool):
    offsets=rng.permutation(len(fit))
    labels,seen,shown=masks(ds.successes[fit],ds.totals[fit],rng)
    total=ds.totals[fit]
    # Fit the teacher on other training paintings before showing its predictions to the adapter.
    predicted=np.empty(shown.shape)
    masked=np.where(seen,shown,np.nan)
    with threadpool_limits(limits=3):
        for group in range(3):
            inside=offsets[group::3]
            p=dense_query(fit[inside],masked[inside])
            ids=np.setdiff1d(fit,fit[inside])
            predicted[inside]=teacher(ds.successes,ds.totals,ids,p,kernel).reshape(shown[inside].shape)
    opt=torch.optim.AdamW([{"params":[p for p in model.parameters() if p.requires_grad],"lr":2.e-5},
                            {"params":head.parameters(),"lr":.00070}],weight_decay=.06)
    scaler=torch.amp.GradScaler("cuda",init_scale=128)
    activity=(total>=5).sum(0)
    weight=(np.median(activity[activity>0])/activity.clip(55))**.38
    weight=torch.tensor(weight.clip(.60,2.1),dtype=torch.float32,device="cuda")
    truth=labels[:,None,:]
    deviation=np.abs(truth-predicted)
    observed=((total[:,None,:]>=5)&~seen).astype(float)
    importance=(deviation*observed).sum((1,2))/observed.sum((1,2)).clip(1.)
    distribution=.45+importance/max(importance.mean(),1.e-6)
    chosen=rng.choice(len(fit),min(len(fit),args.examples),replace=False,p=distribution/distribution.sum())
    start=time.monotonic()
    model.train()
    head.train()
    for i,ids in enumerate(batch_indices(chosen,args.batch),1):
        h=image_vectors(core,processor,[ds.files[p] for p in fit[ids]],pool)
        y=torch.tensor(labels[ids],dtype=torch.float32,device="cuda")
        seen_=torch.tensor(seen[ids],device="cuda")
        n=torch.tensor(total[ids],dtype=torch.float32,device="cuda")
        q=torch.tensor(shown[ids],dtype=torch.float32,device="cuda")
        b=torch.tensor(predicted[ids],dtype=torch.float32,device="cuda")
        z=head(h,b,q,seen_.float())
        _,binary,ranking=vote_loss(z,y,seen_,n,weight)
        loss=binary+.32*ranking+.13*(z-torch.logit(b)).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite residual vote loss at {i}")
        update(loss,opt,scaler)
        if i==1 or i%20==0:
            print("QWEN_RESIDUAL_STEP",args.fold,i,len(chosen),float(binary.detach()),float(ranking.detach()),
                  round(time.monotonic()-start,1),flush=True)


def forecast(scope,features,head,k,n,fit,kernel):
    all_context=dense_query(scope.painting,scope.source)
    with threadpool_limits(limits=3):
        base=teacher(k,n,fit,all_context,kernel).reshape(scope.source.shape)
    q=np.nan_to_num(scope.source)
    avail=np.isfinite(scope.source)
    predictions=[]
    ranks=[]
    with torch.inference_mode():
        for ids in batch_indices(np.arange(len(q)),128):
            img=torch.tensor(features[scope.painting[ids]],dtype=torch.float32,device="cuda")
            ref=torch.tensor(base[ids,None,:],dtype=torch.float32,device="cuda")
            rev=torch.tensor(q[ids,None,:],dtype=torch.float32,device="cuda")
            known=torch.tensor(avail[ids,None,:],dtype=torch.float32,device="cuda")
            after=head(img,ref,rev,known)[:,0]
            predictions.append(torch.sigmoid(after).cpu().numpy())
            ranks.append((after-torch.logit(ref[:,0])).cpu().numpy())
    selector=scope.context,scope.language
    return np.concatenate(predictions)[selector],np.concatenate(ranks)[selector]


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--fold",type=int,choices=(0,1),required=True)
    parser.add_argument("--examples",type=int,default=680)
    parser.add_argument("--batch",type=int,default=8)
    args=parser.parse_args()
    work=args.work
    ds=get_data(work)
    target=work/"qwen8_qlora"
    with np.load(target/f"qwen8_fold{args.fold}_result.npz",allow_pickle=False) as initial:
        held=initial["validating"]
        fit=initial["fitting"]
        truth=initial["cv_truth"]
    scope=simulate(ds.successes,ds.totals,held,3,1000+args.fold)
    np.testing.assert_allclose(scope.truth,truth,atol=1.e-12)
    assert not set(fit).intersection(held) and not set(fit).intersection(ds.dev.painting)
    snapshot=(work/"qwen8_checkpoint_path.txt").read_text().strip()
    rng=np.random.default_rng(421+args.fold)
    torch.manual_seed(471+args.fold)
    model,core=load_qwen(snapshot,12)
    trained=target/f"joint_adapter_fold{args.fold}"/"adapter_model.safetensors"
    set_peft_model_state_dict(model,load_file(str(trained)))
    processor=Processor(snapshot,224)
    head=Correction(model.get_base_model().config.text_config.hidden_size,len(ds.languages)).cuda()
    with threadpool_limits(limits=3):
        kernel=similarities(work,ds)
    with ThreadPoolExecutor(max_workers=4) as pool:
        train(args,work,ds,model,core,processor,head,fit,kernel,rng,pool)
        model.eval()
        head.eval()
        ids=np.union1d(scope.painting,ds.dev.painting)
        adapted=model.get_base_model().config.text_config.hidden_size
        embed=np.zeros((len(ds.names),adapted),np.float16)
        from st2_qwen_qlora import encode
        embed[ids]=encode(core,processor,ds,SimpleNamespace(encode_batch=10),pool,ids)
    model.save_pretrained(target/f"residual_adapter_fold{args.fold}",safe_serialization=True)
    save_file({k:v.detach().cpu().contiguous() for k,v in head.state_dict().items()},
              str(target/f"residual_adapter_fold{args.fold}"/"rank_head.safetensors"))
    cv,dcv=forecast(scope,embed,head,ds.successes,ds.totals,fit,kernel)
    val,dval=forecast(ds.dev,embed,head,ds.successes,ds.totals,fit,kernel)
    np.savez_compressed(target/f"qwen8_fold{args.fold}_residual.npz",cv=cv,dev=val,
                        cv_delta=dcv,dev_delta=dval,paint=scope.positions,lang=scope.language,
                        cv_truth=truth)
    print("QWEN_RESIDUAL_DONE",args.fold,len(ids),torch.cuda.max_memory_allocated()/2**30,flush=True)


if __name__=="__main__":
    main()
