"""Post-launch mechanical learning diagnostic; no real corpus or validation data."""
import sys,json
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import ReviewTransformer,ARCH,pack

def main():
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False);torch.cuda.set_per_process_memory_fraction(.15)
    torch.manual_seed(99001);m=ReviewTransformer(**ARCH).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.01)
    x=pack([[201]*250,[301]*250]*4,'cuda');y=torch.tensor([0.,1.]*4,device='cuda')
    for j in range(101):
        m.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=m(*x).float();loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if j in (0,20,50,100):
            m.eval()
            with torch.no_grad():scores=m(*x);acc=float(((scores>0)==y).float().mean())
            print(json.dumps({'synthetic_step':j,'loss':float(loss),'accuracy':acc}),flush=True)
    assert acc==1.,'Synthetic optimization did not memorize the simple two-class input'
    print('Synthetic optimization passed; no real text, labels, or checkpoints used.')
if __name__=='__main__':main()
