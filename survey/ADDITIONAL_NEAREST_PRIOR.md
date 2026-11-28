# Các prior bổ sung làm hẹp ý tưởng — đọc ngày28/11/2026

Nhãn: **P**=nguồn sơ cấp; **F-sections**=fulltext truy cập được, đọc các phần được chỉ rõ; **reported**=số tác giả, chưa reproduce. Đây là phần bổ sung cho hai review chính, không thay thế chúng. Không coi thiếu benchmark trong paper là đủ chứng minh gap.

## GRACE: chọn teacher theo student đã có prior rất gần

P/F-sections: [arXiv2511.02833v3](https://arxiv.org/html/2511.02833v3),20/12/2025; [ICLR2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/59fa5d049b777d880fdcddba2b24738f-Abstract-Conference.html); [mã tác giả](https://github.com/abhishekpanigrahi1996/GRACE). Đọc§2,§3,§5,AppC.3/D.6/E; OpenReviewPDF gặp challenge, arXivfulltext đọc được.

Teacher tạo responses; student tính gradient CE từng response, chiếu thành vectorh[d]. Chia prompts thànhCfold; tính normalized-gradient secondmoment trên folds còn lại, thêm ridge, rồi spectralweight gradients của foldheldout. Score=mean trace(inv(Sigma_train_regularized)Sigma_heldout). Score thấp gợi ý teacher phù hợp. Đây là scorechọnteacher, không phải loss mới để cập nhật teacher. Encoder fixed-vector cache không đủ thực hiện phép đo.

Reported correlations tốt trên math; AppD.6 cóARC và phản ví dụ thứ tựteacher. §5 thừa nhận repetition có thể làm gradient nhỏ giả; AppC.3 chỉ ra hạn chế liên kết lý thuyết single-step/generalizationbound. Paper cólengthanalysis, nên “thêm lengthnormalization” không tự mới. SimpleEnglish: *Measure how this student reacts to teacher data before expensive training.*

**Suy luận choGR2:** cần loại tên đề tài “teacher lớn chưa chắc tốt, chọn teacher bằnggradient” ở mức chung. Một câu hỏi hẹp hơn là scorechọnteacher có còn đáng tin sau một can thiệp cấu trúcstudent hay không; phải có nearestsearch bổ sung, không suy novelty chỉ từ việc paperchưachạy MiniLM.

## RSR: chọn lời giải theo độ phù hợp cũng đã có

P/F-sections: [ACL2026 long.1950,PDF28trang](https://aclanthology.org/2026.acl-long.1950.pdf); [record](https://aclanthology.org/2026.acl-long.1950/). Đọc§2–5/7,AppendixB.5 vàC. Tác giảkhác labLinhNgoVan.

Input là prompt+lời giảiteacher. Student forward logits[T,V]; lấy rank của tokenđược phát và negative-logprob, trung bình theo tokens; RSR=meanrank/meansurprisal, thấp được ưu tiên. Chọntrajectory/teacher rồi SFTstudent bằngCE; sorting score không cógradient. Không cần teacherlogits. Reported study5students×11teachers; averagecorrelation.86; không phải kết quảGR2. AppB.5 phân biệt GRACE scorecảdataset với RSR scoremỗitrajectory. Giới hạn: chỉ nhìn studentdistribution chưa tự chứng minh solutioncorrectness; compute tokenrank phụ thuộcvocab/model. SimpleEnglish: *Select teaching examples that are informative but still learnable.*

**Suy luận:** không gọi “chọn bàiteacher studenthọcđược thay vì likelihood” là ý tưởngmới. Muốn nghiên cứu data-selection phải soRSR/GRACE và budgettokensequal, không chỉrandomsampling. Trọng tâmGR2 không bắt buộc chuyển sangreasoninggeneration vì priornày tồn tại.

## CALA: paperlab phân biệt teacherutility và distillability

P/F-sections: [arXiv2610.31046v1](https://arxiv.org/html/2610.31046v1),22/10/2026. Đọc§3–5,AppB/C/D. VenueNeurIPS trong danh sáchuser chưa được xác minh bằng proceedings ở lượt này; dùng nhãnpreprint.

Frozen teacherhidden[T,d]→residualadapter→logitcorrection[T,V]. Proxy có virtualascentstep, khôngcommit. Supporttop50 làmKL/JSanchors; gradientbalancing cập nhật adapter, teacherbase giữ nguyên. Inference không chạyproxy. Outputteacher nhằm giảm studentimitation nhưng giữteacherutility: mục tiêu **anti-distillation**, không phải phương pháp giúp studentGR2.

AppD giới hạn threatmodeltraces+next-tokenCE; chưa thử paraphrasing/verifierselectedtraces/budgetlớn. CrossstudentQwen mixed; không uniformdominance. Fluencyjudge làdiagnostic, không correctness. SimpleEnglish: *A useful teacher output need not be equally useful for training a student.*

**Suy luận:** nghiên cứu teacherquality phải tách “teacher tự trả lời tốt” và “student học được”. Không đảo dấuCALA để tự nhận methodKD mới. Không chọn anti-distillation làm hướng củauser chỉ vì labcóbài.

## Querylog và điều đã loại

Queries thực chạy: exacttitleCALA; teacherassistantcapacity; teachercompatibilitygradient2026; structuredpruningnegation; quantizationcalibrationdomainshift2025/2026; staticembeddingscompositional; distillationcounterfactual; GRACEteacherlength; teacher-selectioncompressedstudent; KDpruningcompatibility. Searchmirror chỉ làdiscovery; method ở trên lấyprimaryfulltext. Đã tìmđược CHAD2607.19956, DRQ2610.11226 vàTTQ2603.19296; giao cho hai review chính kiểmfulltext. Không dùng kết quảgenericvision/quantumKDhits để lấp coverageNLP.

Đây là logđọcsource, không experiment. Chưa clone/chạy GRACE/RSR/CALA, không xác nhận replicability hoặc latestofficialcommit. Việc nhìn thấy giới hạn trongpaper không xác nhận chưa có follow-upgiải quyết.
