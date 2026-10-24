#!/usr/bin/env python3
"""Tạo báo cáo tiến độ GR2 từ số liệu JSON THẬT của các script 01/02/03/04.

Ví dụ:
 python scripts/10_make_progress_report.py --frozen results/D03_frozen_full_dev.json \
  --bm25 results/D04_bm25_full_dev.json --data data \
  --out results/BAO_CAO_TUAN_1.md --docx results/BAO_CAO_TUAN_1.docx

Có thể dùng --frozen duy nhất từ ngày 3. Không có kết quả: CHƯA ĐO; không điền số bịa.
Optional --trained PATH, --diagnosis PATH để cập nhật sau SFT và KD.
"""
import argparse,csv,json,re,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

SOURCES = [
('Sentence-BERT (2019)', 'https://aclanthology.org/D19-1410/', 'Hiểu kiến trúc bi-encoder, pooling, cosine và baseline pretrained.'),
('BEIR (2021)', 'https://arxiv.org/abs/2104.08663', 'Xác minh protocol retrieval, nDCG@10, khả năng khác domain; SciFact chỉ một benchmark.'),
('DPR (2020)', 'https://aclanthology.org/2020.emnlp-main.550/', 'Đối chiếu supervised query-positive contrastive learning và in-batch negatives.'),
('Reimers & Gurevych (2020)', 'https://aclanthology.org/2020.emnlp-main.365/', 'Xem output embedding KD và giả thiết về cùng không gian vector.'),
('Relational KD (2019)', 'https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html', 'Kiểm định khi nào pointwise signal kém và relation information hữu ích.'),
('EMO (2025)', 'https://aclanthology.org/2025.emnlp-main.385/', 'Kiểm prior art về token mismatch, CKA, Optimal Transport và feature alignment.'),
('TALAS (2026)', 'https://aclanthology.org/2026.acl-long.1509/', 'Kiểm prior art về capacity gap, chọn layer và huấn luyện hiệu quả.'),
('LEAF (2026)', 'https://aclanthology.org/2026.acl-long.2008/', 'Kiểm sự trùng lặp với compact retrieval KD và teacher-compatible asymmetric retrieval.'),
('ADAM (2024)', 'https://aclanthology.org/2024.findings-acl.692/', 'Kiểm vấn đề negative examples và teacher soft-score; tránh nhận sampling là ý tưởng mới.')]

def read(path):
 if not path:return None
 p=Path(path)
 if not p.is_file():raise SystemExit(f'Thiếu file: {p}. Hãy chạy thí nghiệm trước; báo cáo không tự chế số.')
 with p.open(encoding='utf8') as f:return json.load(f)

def pctnum(x,precision=4):
 return 'CHƯA ĐO' if x is None else f'{float(x):.{precision}f}'

def number(x):
 return 'CHƯA ĐO' if x is None else str(x)

def error_file(path):
 return str(Path(path).with_suffix(''))+'_error_cases.json'

def verify_meta(metric_groups):
 warnings=[]
 rows=[x for _,lst in metric_groups for x in lst]
 if not rows:return ['Chưa có số liệu nào. Hãy chạy frozen teacher/student trên tập dev đã tạo.']
 bases={(r.get('split'),r.get('subset')) for r in rows if 'split' in r and 'subset' in r}
 if len(bases)>1:warnings.append(f'KHÔNG ĐỒNG NHẤT split/subset: {bases}; không so trực tiếp.')
 if any(r.get('split')=='test' for r in rows):warnings.append('CẢNH BÁO: có official test; không dùng để chọn phương pháp hoặc hyperparameters.')
 counts={int(r['n_queries']) for r in rows if r.get('n_queries') is not None}
 if len(counts)>1:warnings.append(f'Khác số lượng query giữa các run: {counts}; phải đánh giá lại cùng query IDs.')
 return warnings

def qids_from_errors(path,kind):
 if not path:return None
 p=Path(path)
 if not p.exists():return None
 raw=read(path)
 if kind=='frozen':
  by_model={k:{r['query_id'] for r in v} for k,v in raw.items()}
  return by_model
 if kind=='bm25':return {'BM25':{r['qid'] for r in raw}}
 return None

def check_query_ids(frozen_path,bm25_path,trained_path):
 runs=[]
 for f,kind in [(frozen_path,'frozen'),(trained_path,'frozen')]:
  if f:
   v=qids_from_errors(error_file(f),kind)
   if v:runs.extend([(label,q) for label,q in v.items()])
 if bm25_path:
  p=str(Path(bm25_path).with_suffix(''))+'_ranked.json'
  v=qids_from_errors(p,'bm25')
  if v:runs.extend([(label,q) for label,q in v.items()])
 if len(runs)<2:return None
 sizes={name:len(v) for name,v in runs}
 q0=runs[0][1]
 return {'aligned':all(q==q0 for _,q in runs[1:]),'counts':sizes}

def find_cases(frozen_path, data_dir, max_cases=4):
 ef=error_file(frozen_path) if frozen_path else None
 if not ef or not Path(ef).exists():return []
 errors=read(ef)
 docs=queries=None
 # Use metadata/real query IDs as source; no invented text.
 try:
  from common import load_scifact
  docs,queries,_=load_scifact(data_dir,'train',False,0,'dev')
 except Exception:
  pass
 candidates=[]
 for model,rs in errors.items():
  for r in sorted(rs,key=lambda r:r.get('ndcg10',999))[:max_cases]:
   qid=r['query_id'];ranked=r.get('top10',[])
   candidates.append({'model':model,'query_id':qid,'ndcg10':r.get('ndcg10'),
      'query':queries.get(qid,'[Cần dữ liệu SciFact trên máy để hiển thị câu query]') if queries else '[Chưa tải corpus/queries]',
      'positives':r.get('positive_ids',[]),'top1':ranked[0] if ranked else '—',
      'top1_text':(docs.get(ranked[0],'')[:150].replace('\n',' ') if docs and ranked else '')})
 return candidates[:max_cases]

def to_metric_rows(payload,tag):
 if payload is None:return []
 payload=payload if isinstance(payload,list) else [payload]
 if not all(isinstance(i,dict) for i in payload):raise SystemExit(f'{tag}: dữ liệu không đúng schema metric JSON.')
 return payload

def make_markdown(a):
 frozen=to_metric_rows(read(a.frozen),'frozen') if a.frozen else []
 bm25=to_metric_rows(read(a.bm25),'bm25') if a.bm25 else []
 trained=to_metric_rows(read(a.trained),'trained') if a.trained else []
 diagnosis=read(a.diagnosis) if a.diagnosis else None
 groups=[('Frozen pretrained',frozen),('Đối chứng BM25',bm25),('Student sau huấn luyện',trained)]
 warnings=verify_meta(groups)
 alignment=check_query_ids(a.frozen,a.bm25,a.trained)
 if alignment is not None and not alignment['aligned']:
  warnings.append(f'Có query IDs KHÁC NHAU giữa các runs, số query: {alignment["counts"]}. Không so số trực tiếp.')
 if alignment is None and (len(frozen)+len(trained)+len(bm25)>1):
  warnings.append('Thiếu một số per-query logs; chưa kiểm được danh sách query IDs trùng khớp. Lưu `*_error_cases.json` và `*_ranked.json`.')
 lines=[]
 def add(s=''):lines.append(s)
 add('# BÁO CÁO KHẢO SÁT / TIẾN ĐỘ GR2 — Knowledge Distillation cho Compact Text Embeddings')
 add(f'**Ngày tổng hợp:** {datetime.now(ZoneInfo('Asia/Bangkok')).date().isoformat()} · **Trạng thái:** {"Có kết quả đo" if any(x for _,x in groups) else "Chưa chạy thực nghiệm"} · **Loại nghiên cứu:** Khảo sát phương pháp Knowledge Distillation.')
 add('')
 add('## 1. Đặt vấn đề và mục tiêu')
 add('Text embedding models tạo các vector dùng để so sánh văn bản. Một student gọn nhẹ có khả năng giảm chi phí so với một teacher lớn nhưng chưa chắc giữ được chất lượng biểu diễn. Dự án nghiên cứu **cơ chế chuyển giao tri thức (KD)**; semantic retrieval là môi trường đo tác dụng của embeddings. Đối chứng SFT/BM25 không phải mục tiêu chuyển hướng khỏi KD.')
 add('')
 add('## 2. Research questions đang khảo sát — chưa xác nhận gap')
 add('**RQ0:** Teacher có thực sự tốt hơn pretrained compact student trên SciFact retrieval không, và chi phí khác nhau thế nào?')
 add('**RQ1:** Các tín hiệu output embedding, ranking score và relation có cải thiện student so với cùng-backbone SFT hay không?')
 add('**RQ2:** Chất lượng retrieval có tương ứng với thay đổi cấu trúc representation hay không, nếu không cần kiểm tra nguyên nhân nào?')
 add('')
 add('## 3. Thiết lập thực nghiệm')
 add('- Teacher ứng viên: `sentence-transformers/all-mpnet-base-v2`; Student ứng viên: `sentence-transformers/all-MiniLM-L6-v2`. Chỉ khẳng định model nào được chạy ở bảng kết quả bên dưới.')
 add('- Dataset: BEIR SciFact. Script tách `qrels/train.tsv` theo SHA256(query ID) thành `fit` 80% và `dev` 20%. Đây là **custom dev**, không phải official dev.')
 add('- Primary metrics: nDCG@10 (chất lượng vị trí tài liệu đúng), Recall@10 (tỷ lệ tài liệu liên quan trong top 10), CPU batch-1 p50/p95 nếu đo được.')
 add('- `Frozen`: chỉ forward, không huấn luyện. `SFT`: huấn luyện student từ nhãn; `KD`: student học thêm supervision của teacher; teacher frozen.')
 add('- **Không dùng official test để lựa chọn model/loss.**')
 add('')
 add('## 4. Kết quả đo: nguồn là file JSON, không điền số giả')
 add('| Giai đoạn | Model / đối chứng | #Query | nDCG@10 | Recall@10 | #Params | CPU p50 (ms) | CPU p95 (ms) |')
 add('|---|---|---:|---:|---:|---:|---:|---:|')
 for phase,ls in groups:
  if not ls:
   add(f'| {phase} | CHƯA CHẠY | — | — | — | — | — | — |')
  for r in ls:
   model=str(r.get('model','(không rõ)')).replace('|','/')
   add(f'| {phase} | `{model}` | {number(r.get("n_queries"))} | {pctnum(r.get("ndcg@10"))} | {pctnum(r.get("recall@10"))} | {number(r.get("model_params"))} | {pctnum(r.get("cpu_p50_ms"),2)} | {pctnum(r.get("cpu_p95_ms"),2)} |')
 add('')
 add('**Nguồn số liệu trên máy:** '+', '.join('`'+x+'`' for x in [a.frozen,a.bm25,a.trained] if x) if any([a.frozen,a.bm25,a.trained]) else '**Nguồn số liệu:** chưa có file JSON.')
 add('')
 add('### Lưu ý trước khi diễn giải')
 for w in warnings:add('- '+w)
 if not warnings:add('- Các run có split/subset và số query phù hợp; nếu có per-query log đã kiểm đồng nhất query IDs. Điều này chưa thay thế kiểm tra điều kiện huấn luyện/seed/model revision.')
 if alignment and alignment['aligned']:
  add('- Query IDs của các kết quả đã cung cấp được xác minh trùng nhau từ per-query logs.')
 add('- Frozen difference không chứng minh KD có hiệu quả. Train loss giảm cũng không chứng minh retrieval quality tăng.')
 add('')
 add('## 5. Quan sát lỗi và câu hỏi tiếp theo')
 cases=find_cases(a.frozen,a.data)
 if cases:
  add('| Checkpoint | Query ID | Nội dung query | nDCG@10 | Top-1 | Gold relevant IDs |')
  add('|---|---|---|---:|---|---|')
  for c in cases:
   def clean(t):return str(t).replace('|','/').replace('\n',' ')[:190]
   add(f'| `{clean(c["model"])}` | {clean(c["query_id"])} | {clean(c["query"])} | {pctnum(c["ndcg10"])} | {clean(c["top1"])} | {clean(",".join(c["positives"]))} |')
 else:
  add('**CHƯA PHÂN TÍCH LỖI**. Chạy `01_frozen.py` để tạo `*_error_cases.json`; lưu query text và top documents để khảo sát nguyên nhân ranking sai.')
 add('')
 if diagnosis:
  add('### Đánh giá thay đổi theo từng query (khi có student đã train)')
  for row in diagnosis[:4]:
   add(f'- `{row.get("base")}` → `{row.get("candidate")}`: delta nDCG@10 = {pctnum(row.get("mean_delta_ndcg10"))}, {row.get("wins",0)} queries cải thiện, {row.get("losses",0)} giảm, {row.get("ties",0)} không đổi; CI={row.get("paired_bootstrap_95_ci")}. Đây là đánh giá thăm dò, chưa chứng minh nguyên nhân.')
 else:
  add('**CHƯA CÓ so sánh query-level giữa SFT và KD.** Bổ sung sau khi huấn luyện, đánh giá trên cùng dev và chạy `04_diagnose.py`.')
 add('')
 add('## 6. Những paper cần khảo sát tiếp và MỤC ĐÍCH cụ thể')
 add('| Paper | Nguồn | Câu hỏi phải trả lời khi đọc |')
 add('|---|---|---|')
 for title,url,purpose in SOURCES:add(f'| {title} | {url} | {purpose} |')
 add('')
 add('**Lý do tiếp tục literature review:** không phải để tìm một loss nghe mới, mà để xác minh kết quả mình quan sát đã được giải thích/khắc phục trong nghiên cứu nào, và chọn baseline mạnh cần đối chiếu. EMO/TALAS/LEAF đặc biệt quan trọng để tránh trùng những phương pháp embedding KD gần nhất.')
 add('')
 add('## 7. Công việc tiếp theo (có điều kiện rõ)')
 add('1. **Nếu chưa có frozen results:** chạy teacher + student trên **full custom dev**, kiểm nDCG/Recall/latency và ví dụ lỗi.')
 add('2. **Nếu chưa có BM25:** bổ sung cùng query partition để biết retrieval setting có hợp lý và tạo đối chứng không KD.')
 add('3. **Nếu đã có frozen teacher/student:** kiểm teacher task advantage và loại lỗi chính, khảo sát model pair nếu teacher không tốt hơn.')
 add('4. **Nếu chưa có SFT:** train student SFT, đánh giá trên full dev bằng `01_frozen.py` (dùng `--no-cache` khi checkpoint cùng path có thể đã đổi).')
 add('5. **Khi baseline ổn:** chạy score-KD, output-MSE KD, relation-KD. Đối chiếu SFT cùng student và cùng data/steps, tăng seeds và đọc source code/paper trước khi claim method.')
 add('6. **Nếu KD không cải thiện:** kiểm teacher signal, projection/λ gradient scales, false negatives, student capacity và prior art. Không tự động bỏ lĩnh vực KD.')
 add('')
 add('## 8. Giới hạn & đề nghị thầy phản biện')
 add('- Dataset SciFact nhỏ và thuộc một domain; chưa thể nói mọi embedding task có kết luận tương tự.')
 add('- Số liệu run ngắn (3–30 queries hoặc 20 steps) chỉ là smoke/pilot; chưa đủ để tuyên bố cải thiện có ý nghĩa.')
 add('- Teacher/student pretrained từ nguồn khác nhau, có thể khác architecture và data; teacher to hơn không đảm bảo retrieval tốt hơn.')
 add('- Các prototype KD chưa tái lập chính xác EMO/TALAS/LEAF, và chưa có research gap mới được xác nhận.')
 add('**Hai câu hỏi muốn hỏi thầy:** (1) SciFact retrieval có phù hợp làm setting đầu hay nên bổ sung STS/domain gần hơn với lab? (2) Với các failure cases thực đo, nên so prior-art method nào trước khi đề xuất can thiệp?')
 add('')
 add('---')
 add('**Tự động tạo bởi `scripts/10_make_progress_report.py`. Những số không xuất hiện trong JSON đều ghi CHƯA ĐO. Không sử dụng báo cáo từ dữ liệu giả để trình bày kết quả khoa học.**')
 return '\n'.join(lines)+'\n',groups,warnings

def save_csv(groups,path):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 keys=['phase','model','split','subset','n_queries','ndcg@10','recall@10','model_params','cpu_p50_ms','cpu_p95_ms']
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
  for phase,rs in groups:
   for r in rs:writer.writerow({k:phase if k=='phase' else r.get(k,'') for k in keys})

def to_docx(markdown,path):
 try:from docx import Document
 except ImportError:raise SystemExit('Để xuất Word: pip install python-docx')
 from docx.shared import Pt,Inches,RGBColor
 doc=Document();sec=doc.sections[0];sec.top_margin=Inches(.78);sec.bottom_margin=Inches(.72)
 styles=doc.styles;styles['Normal'].font.name='Aptos';styles['Normal'].font.size=Pt(9)
 for n in ['Heading 1','Heading 2']:
  styles[n].font.name='Aptos Display';styles[n].font.color.rgb=RGBColor(14,85,94)
 lines=markdown.splitlines();i=0
 while i<len(lines):
  s=lines[i]
  if not s.strip():i+=1;continue
  if s.startswith('|'):
   rows=[]
   while i<len(lines) and lines[i].startswith('|'):
    cells=[x.strip() for x in lines[i].strip().strip('|').split('|')]
    if cells and not all(re.fullmatch('[-: ]+',x) for x in cells):rows.append(cells)
    i+=1
   if rows:
    t=doc.add_table(rows=1,cols=len(rows[0]));t.style='Light Shading Accent 1'
    for j,c in enumerate(rows[0]):t.cell(0,j).text=c
    for row in rows[1:]:
     tr=t.add_row()
     for j,c in enumerate(row[:len(rows[0])]):tr.cells[j].text=c
    for tr in t.rows:
     for c in tr.cells:
      for para in c.paragraphs:
       for run in para.runs:run.font.size=Pt(7.3 if len(rows[0])>5 else 8)
   continue
  if s.startswith('# '):doc.add_heading(s[2:],0)
  elif s.startswith('## '):doc.add_heading(s[3:],1)
  elif s.startswith('### '):doc.add_heading(s[4:],2)
  elif s.startswith('- '):doc.add_paragraph(s[2:],style='List Bullet')
  elif re.match(r'^\d+\. ',s):doc.add_paragraph(re.sub(r'^\d+\. ','',s),style='List Number')
  elif s=='---':doc.add_paragraph('')
  else:doc.add_paragraph(s.replace('**','').replace('`',''))
  i+=1
 out=Path(path);out.parent.mkdir(parents=True,exist_ok=True);doc.save(out)


def main():
 p=argparse.ArgumentParser(description='Tạo báo cáo tự động, KHÔNG BỊA SỐ')
 p.add_argument('--frozen',help='JSON từ 01_frozen.py (teacher/student)')
 p.add_argument('--bm25',help='JSON từ 03_bm25.py')
 p.add_argument('--trained',help='JSON từ 01_frozen.py sau SFT/KD')
 p.add_argument('--diagnosis',help='JSON từ 04_diagnose.py')
 p.add_argument('--data',default='data',help='Thư mục BEIR SciFact')
 p.add_argument('--out',default='results/BAO_CAO_GR2.md')
 p.add_argument('--docx',help='Tạo thêm báo cáo Word')
 p.add_argument('--csv',help='Tạo bảng metrics CSV, mặc định thay đuôi out bằng .csv')
 a=p.parse_args()
 body,groups,warnings=make_markdown(a)
 out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(body,encoding='utf8')
 save_csv(groups,a.csv or str(out.with_suffix('.csv')))
 if a.docx:to_docx(body,a.docx)
 print('Đã tạo báo cáo:',out)
 if a.docx:print('Đã tạo Word:',a.docx)
 print('Đã tạo CSV:',a.csv or str(out.with_suffix('.csv')))
 for w in warnings:print('CẦN LƯU Ý:',w)
 print('Đã đọc: '+str(sum(len(g) for _,g in groups))+' record(s) từ JSON. Không thêm điểm giả.')

if __name__=='__main__':main()
