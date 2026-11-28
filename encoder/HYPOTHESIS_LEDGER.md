# Hypothesis ledger — giữ cả chứng cứ bất lợi

29/11/2026. Khóa recovery pilot matrix trước khi mở dev; các quan sát dưới đây chỉ fit.

## Câu hỏi trước khi screen

PASER đã dùng output divergence cho recovery selection. Ta nghi score không có dấu có thể lẫn beneficial changes, nên kiểm signed gold-margin damage ngoài hard/DMU/JSD và unsigned ablation. Đây là potential mechanism, không claim novelty.

## Quan sát fit512, checkpoint NLI công khai

- Full RoBERTa-base125M:488/512đúng (95.3125%); pruned8even96.3M:308/512đúng (60.15625%).
- Full-correct→pruned-wrong191; reverse transition11; cả hai sai13. Independent teacher355M đúng481/512.
- Cùng128samples được chọn từ teacher-correct pool với class/length-bin matching: JSD lấy83mẫu thuộc191lỗi mới, damage lấy78, random60. Chọn nhiều lỗi hơn chưa chứng minh recovery tốt hơn.
- Damage/unsigned overlap127/128=99.21875%; damage/JSD overlap76/128=59.375%; damage/hard overlap56/128=43.75%.

**Diễn giải bất lợi:** component “có dấu” gần như không tạo khác biệt với unsigned trong setting này. Nếu damage thắngJSD thì chưa thể quy cho directional filtering; có thể do gold margin magnitude/confidence. Không đặt tên directional KD method từ screen này. Nếu full runs unsigned ngang damage, phải loại causal story về sign. Screen chỉ một depth/rule/source checkpoint, có upstream MNLI exposure.

## Các kiểm định tiếp theo đã định

CPU feasibility matrix random/JSD/damage×CE/KD,40updates,seed42, giữ cùng initializer/selected IDs cho CE/KD. Đây chỉ kiểm pipeline/short recovery. Main clean GPU matrix còn hard/DMU/unsigned/all-data, depths6/8,1000updates và3recovery seeds; task-training của teacher/full student chỉfit từraw pretrained. Không đổi loss để cứu sign hypothesis sau quan sát này.

Nếu không có stable advantage sau các controls, đóng criterion này và dùng kết quả âm trong báo cáo. Không gọi việc đổi sang model khác sau khi nhìn dev là xác nhận hypothesis ban đầu. Báo cáo GPU hiện vẫn unrun cho tới có artifacts thật.

## Short recovery đã chạy xong, chưa clean/multi-seed

6runs×40updates, student96.3M, một seed; dev128 từ MNLI train, upstream exposure đã khai rõ. Damage+CE84.375%, random+CE80.469%, JSD+CE78.125%; damage+KD82.031%. Không có tín hiệu KD bổ sung từ bảng này. DamageCE−JSDCE conditional group-bootstrapCI[0.0078125,0.1171875]; DamageCE−RandomCECI[-0.0234375,0.1015625]. Các CI là pointwise, không corrected multiple comparisons, không cross-seed/clean-test evidence.

Quan sát quan trọng: random+CE sửa52/61lỗi do nén trong dev, damage+CE sửa49/61; nhưng random+CE làm mất13/64mẫu sống sót đúng, damage+CE chỉ mất5/64. Vì vậy điểm cao hơn không chứng minh criterion sửa nhiều damage hơn. H1 “targeted damage repair” chưa được ủng hộ như dự đoán; một interpretation cần kiểm tiếp là recovery–retention tradeoff. PIEs và recovery-retention prior đã rất gần, nên không gọi việc đo tradeoff là novelty.
