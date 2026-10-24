"""Read SciFact as *data*, before loading any encoder. No CUDA/transformer needed.
The dev subset is a custom SHA256 split of official TRAIN qrels.
BEIR: Thakur et al. (2021) https://arxiv.org/abs/2104.08663
"""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from common import load_scifact,get_dataset
from trace_utils import section,text_preview

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--data',default='data');p.add_argument('--download',action='store_true')
 p.add_argument('--samples',type=int,default=3)
 args=p.parse_args()
 section('A','FOLDER STRUCTURE','Corpus, queries, qrels are three separate files')
 root=get_dataset(args.data,args.download)
 for f in sorted(root.rglob('*')):
  if f.is_file():print('  ',f.relative_to(root),'bytes=',f.stat().st_size)
 all_docs,fitq,fitrels=load_scifact(args.data,'train',False,0,'fit')
 _,devq,devrels=load_scifact(args.data,'train',False,0,'dev')
 section('B','SCI FACT TRAIN QUERY PARTITION','SHA256 mod 5: custom 80/20 split, NOT an official SciFact dev')
 print('  corpus total=',len(all_docs),'fit labeled queries=',len(fitq),'dev labeled queries=',len(devq))
 print('  fit/dev overlap=',len(set(fitq)&set(devq)),'(MUST BE 0)')
 assert not(set(fitq)&set(devq))
 for subset,queries,qrels in [('FIT TRAIN',fitq,fitrels),('DEV HOLDOUT',devq,devrels)]:
  section(subset,'QUERY -> RELEVANT DOCUMENT ID -> ACTUAL DOCUMENT TEXT','This is the exact supervision used in training/evaluation')
  for qid in sorted(queries)[:args.samples]:
   text_preview(f'  Query qid={qid}',queries[qid])
   positives=sorted(qrels[qid]);print('    qrels positive document IDs=',positives)
   for did in positives[:2]:text_preview(f'    positive doc id={did}',all_docs[did],170)
 section('C','SCIENCE VALIDITY','All queried texts are from the same corpus; only FIT qrels used for training')
 print('  Dataset source: https://github.com/beir-cellar/beir / SciFact benchmark')
 print('  Note: official test must remain sealed until all experimental choices are frozen.')
if __name__=='__main__':main()
