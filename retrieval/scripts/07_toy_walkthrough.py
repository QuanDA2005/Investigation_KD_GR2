"""Fully offline, fully transparent educational KD demo, intentionally NOT a real encoder.
Run on laptop: python scripts/07_toy_walkthrough.py --method score_kd
Token IDs, embeddings, cosine, positive pairs, CE, KD, gradients, and optimizer.
Sources:
- Soft target KD / temperature: Hinton et al. (2015) https://arxiv.org/abs/1503.02531
- Sentence embedding and bi-encoder: SBERT (2019) https://aclanthology.org/D19-1410/
- Supervised in-batch query-doc CE family: DPR (2020) https://aclanthology.org/2020.emnlp-main.550/
- Similarity-geometry transfer: Tung & Mori (2019) https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html
- Score/listwise knowledge transfer family: RocketQAv2 (2021) https://aclanthology.org/2021.emnlp-main.224/
- Output sentence embedding regression family: Reimers & Gurevych (2020) https://aclanthology.org/2020.emnlp-main.365/
IMPORTANT: This specific toy pipeline, fixed strings, 0.5 KD weight, matrices and loss combination
are OUR DIDACTIC EXAMPLES, not verbatim paper implementations or empirical findings.
"""
import argparse
import math
import torch
import torch.nn.functional as F
from trace_utils import section,explain,text_preview
import trace_utils

QUERIES=['small model distillation','semantic text retrieval','cat drinks milk']
DOCS=['knowledge distillation compresses small model','semantic retrieval finds text','cat drinks milk']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['sft','output_mse','score_kd','relation_kd'],default='score_kd')
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--lr',type=float,default=.05)
    p.add_argument('--pause',action='store_true',help='Stop after each explanation header: press Enter to continue')
    args=p.parse_args()
    trace_utils.PAUSE_BETWEEN_STAGES=args.pause
    torch.manual_seed(7)
    section('0','DEMO HOAN TOAN GIA LAP: KHONG TAI MODEL/DATA','Hieu duoc toan bo phep toan truoc khi doc Transformer code')
    print('  PHUONG PHAP:',args.method)
    print('  Teacher = toy nn.Embedding( ... ,4); Student = toy nn.Embedding( ... ,2).')
    print('  Teacher va student KHONG la MPNet hay MiniLM. Ket qua KHONG phai research benchmark.')
    section('1','INPUT: 3 (query, positive document) PAIRS','Dau vao training la van ban + nhan duong tinh (q_i -> d_i)')
    for i,(q,d) in enumerate(zip(QUERIES,DOCS)):
        print(f'  q{i} = {q!r}\n  d{i}+ = {d!r}   <-- ground truth positive document',flush=True)
    vocab={'[PAD]':0,'[UNK]':1}
    for phrase in QUERIES+DOCS:
        for word in phrase.lower().split():
            if word not in vocab:vocab[word]=len(vocab)
    def tokenize(texts):
        seqs=[[vocab[w] for w in t.lower().split()] for t in texts]
        maxlen=max(map(len,seqs))
        ids=torch.tensor([s+[0]*(maxlen-len(s)) for s in seqs],dtype=torch.long)
        mask=(ids!=0).float()
        return ids,mask
    qi,qmask=tokenize(QUERIES);di,dmask=tokenize(DOCS)
    section('2','TOKENIZER CUC KY DON GIAN (SPLIT THEO DAU CACH)','Word -> ID; dem da duoc pad ve cung length')
    print('  vocabulary =',vocab)
    explain('Q input_ids',qi);explain('Q attention_mask',qmask)
    explain('D input_ids',di);explain('D attention_mask',dmask)
    section('3','MO HINH: TRA BANG EMBEDDING VA AVERAGE POOLING','MO PHONG input -> token vector -> sentence vector; KHONG phai self-attention')
    teacher=torch.nn.Embedding(len(vocab),4,padding_idx=0)
    student=torch.nn.Embedding(len(vocab),2,padding_idx=0)
    with torch.no_grad():teacher.weight.mul_(1.8)
    teacher.eval()
    for par in teacher.parameters():par.requires_grad_(False)
    def forward(model,ids,mask,tag,verbose=True):
        tok=model(ids);summed=(tok*mask.unsqueeze(-1)).sum(dim=1)
        count=mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
        avg=summed/count;norm=F.normalize(avg,p=2,dim=-1)
        if verbose:
            explain(tag+' token_vectors [batch,len,dim]',tok)
            explain(tag+' masked mean sentence_vectors',avg)
            explain(tag+' L2 normalized embeddings',norm)
        return norm
    opt_params=list(student.parameters())
    proj=None
    if args.method=='output_mse':
        proj=torch.nn.Linear(2,4,bias=False)
        opt_params+=list(proj.parameters())
        print('  Output-KD: Them Linear projection W:2 -> 4 de so duoc embeddings (custom design).')
    opt=torch.optim.SGD(opt_params,lr=args.lr)
    for step in range(1,args.steps+1):
        section('4',f'STEP {step}: TEACHER FORWARD, KHONG LUU GRADIENT','Teacher cung van ban, vectors 4 chieu, chi tao supervision')
        with torch.no_grad():
            tq=forward(teacher,qi,qmask,'T query',verbose=(step==1))
            td=forward(teacher,di,dmask,'T docs',verbose=(step==1))
        print('  Teacher parameters requires_grad =',[p.requires_grad for p in teacher.parameters()])
        section('5',f'STEP {step}: STUDENT FORWARD, CO GRADIENT','Student vectors 2 chieu (hoac projection len 4D)')
        sq=forward(student,qi,qmask,'S query',verbose=(step==1))
        sd=forward(student,di,dmask,'S docs',verbose=(step==1))
        if proj is not None:
            sq=F.normalize(proj(sq),dim=-1)
            sd=F.normalize(proj(sd),dim=-1)
            explain('S projected query 4D',sq)
        temp=.2 # a transparent pedagogical choice, NOT a tuned value
        section('6',f'STEP {step}: SCORE MATRIX & LABELS','Row=query; column=document; diagonal (q_i,d_i) are positives')
        scores=(sq@sd.T)/temp
        explain('scores (3,3)',scores,max_items=9)
        labels=torch.arange(len(QUERIES))
        explain('labels [0,1,2]',labels)
        ce=F.cross_entropy(scores,labels)
        print(f'  supervised contrastive/in-batch CE = {ce.item():.6f}')
        kd=scores.new_zeros(())
        section('7',f'STEP {step}: THEM TEACHER SIGNAL IF KD','Moi signal la mot gia thuyet khac nhau; cac family deu co prior art')
        if args.method=='sft':
            print('  Khong co teacher KD signal; optimize task CE only.')
        elif args.method=='output_mse':
            kd=.5*(F.mse_loss(sq,tq)+F.mse_loss(sd,td))
            print('  Source family: Reimers & Gurevych 2020 (embedding regression); projection custom.')
        elif args.method=='score_kd':
            teacher_scores=tq@td.T/temp
            teacher_p=F.softmax(teacher_scores,dim=1)
            student_logp=F.log_softmax(scores,dim=1)
            explain('T score matrix',teacher_scores,max_items=9)
            explain('P_T = teacher softmax per query',teacher_p,max_items=9)
            explain('P_S = student softmax per query',student_logp.exp(),max_items=9)
            kd=F.kl_div(student_logp,teacher_p,reduction='batchmean')
            print('  Family: listwise KD RocketQAv2 2021; exact fixed-teacher KL is our baseline.')
        elif args.method=='relation_kd':
            rtq=tq@tq.T;rsq=sq@sq.T;rtd=td@td.T;rsd=sd@sd.T
            explain('R_T queries',rtq,max_items=9);explain('R_S queries',rsq,max_items=9)
            kd=.5*(F.mse_loss(rsq,rtq)+F.mse_loss(rsd,rtd))
            print('  Family: similarity preserving Tung&Mori 2019; NOT identical RKD angle/distance.')
        print(f'  KD loss raw = {kd.item():.8f}')
        weight=.5
        total=ce+weight*kd
        print(f'  total = supervised CE({ce.item():.6f}) + {weight}*KD({kd.item():.8f}) = {total.item():.8f}')
        section('8',f'STEP {step}: BACKWARD -> GRADIENT -> OPTIMIZER','Only student weights (+ projection if present) receive gradient')
        before=student.weight.detach().clone()
        opt.zero_grad(set_to_none=True)
        total.backward()
        explain('student token embedding gradient',student.weight.grad,max_items=8)
        print('  teacher.weight.grad =',teacher.weight.grad)
        opt.step()
        delta=(student.weight.detach()-before)
        explain('student parameter change after SGD',delta,max_items=8)
        print(f'  ||delta student||_2={torch.linalg.vector_norm(delta):.8f}')
        section('9',f'STEP {step}: SAU KHI UPDATE','Chay lai forward, nhin student score co thay doi khong')
        with torch.no_grad():
            sq2=forward(student,qi,qmask,'S query after update',verbose=False)
            sd2=forward(student,di,dmask,'S doc after update',verbose=False)
            if proj is not None:sq2=F.normalize(proj(sq2),dim=-1);sd2=F.normalize(proj(sd2),dim=-1)
            new=sq2@sd2.T/temp
            explain('student score matrix after update',new,max_items=9)
            print('  Diagonal scores before:',torch.diag(scores.detach()).numpy().round(4))
            print('  Diagonal scores after :',torch.diag(new).numpy().round(4))
    section('10','KET LUAN DEMO','Thay doi weight khong dong nghia nDCG tren SciFact tot hon. Can model, data va qrels that de validate.')
    print('  Chay tiep: python scripts/08_trace_real_encoder.py --model sentence-transformers/all-MiniLM-L6-v2 --device cpu')

if __name__=='__main__':main()
