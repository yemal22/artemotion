"""Re-evaluate frozen Qwen adapters at higher input resolution."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from refine import GradedTranslation
from st2 import simulate
from st2_qwen_qlora import get_data, Processor, VotePanel, load_qwen, encode, head_forecast


def run(work,fold):
    ds=get_data(work)
    directory=work/"qwen8_qlora"
    with np.load(directory/f"qwen8_fold{fold}_result.npz",allow_pickle=False) as cached:
        train=cached["fitting"]
        held=cached["validating"]
        truth=cached["cv_truth"]
    validated=simulate(ds.successes,ds.totals,held,3,1000+fold)
    np.testing.assert_array_equal(truth,validated.truth)
    snapshot=(work/"qwen8_checkpoint_path.txt").read_text().strip()
    model,core=load_qwen(snapshot,12)
    checkpoint=directory/f"joint_adapter_fold{fold}"
    book=load_file(str(checkpoint/"adapter_model.safetensors"))
    set_peft_model_state_dict(model,book)
    grade=GradedTranslation(ds.successes,ds.totals,train)
    head=VotePanel(model.get_base_model().config.text_config.hidden_size,grade).cuda()
    head.load_state_dict(torch.load(checkpoint/"vote_head.pt",map_location="cuda",weights_only=True))
    head.eval()
    model.eval()
    # This pass measures raw head transfer only, so the fitted paintings need no re-encoding.
    images=np.union1d(validated.painting,ds.dev.painting)
    processor=Processor(snapshot,336)
    with ThreadPoolExecutor(max_workers=4) as pool:
        h=encode(core,processor,ds,SimpleNamespace(encode_batch=8),pool,images)
    features=np.zeros((len(ds.files),h.shape[1]),dtype=h.dtype)
    features[images]=h
    cv=head_forecast(head,validated,features)
    dev=head_forecast(head,ds.dev,features)
    np.savez_compressed(directory/f"qwen8_fold{fold}_highres.npz",cv=cv,dev=dev,
                        paint=validated.positions,lang=validated.language,cv_truth=truth)
    print("QWEN_HIGHRES_DONE",fold,len(images),flush=True)


if __name__=="__main__":
    args=ArgumentParser(description=__doc__)
    args.add_argument("--work",type=Path,required=True)
    args.add_argument("--fold",type=int,required=True,choices=(0,1))
    p=args.parse_args()
    run(p.work,p.fold)
