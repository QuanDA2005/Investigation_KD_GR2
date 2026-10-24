# Phân tích Teacher vs Student (frozen pretrained)

- Nguồn: `results\D03_frozen_full_dev_error_cases.json`
- Số query ghép được: **169**
- Teacher tốt hơn: **36** (21.3%)
- Student tốt hơn: **27** (16.0%)
- Bằng nhau: **106** (62.7%)
- Trung bình nDCG@10 teacher: **0.669979**
- Trung bình nDCG@10 student: **0.653354**
- Chênh lệch teacher − student: **+0.016624**

Các nhóm chỉ dựa trên nDCG@10 từng query. Bằng nhau không đồng nghĩa top-10 giống nhau.
Phân tích trước KD; không suy ra tác động nhân quả của distillation.

## Teacher tốt hơn nhiều nhất

### Query 1215

**Query:** The effect of Lipopolysaccharides on kidney barrier function is dependent on inflammation levels.

**nDCG@10:** teacher=1.0000, student=0.2891, Δ=+0.7109

**Gold IDs:** 16355392

- Gold `16355392`: Modification of kidney barrier function by the urokinase receptor

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `16355392` | ✓ | `4423401` |  |
| 2 | `37336085` |  | `27545868` |  |
| 3 | `5798227` |  | `27093166` |  |
| 4 | `11616424` |  | `29509926` |  |
| 5 | `27665523` |  | `34469966` |  |
| 6 | `45401535` |  | `9159125` |  |
| 7 | `118568` |  | `5798227` |  |
| 8 | `28517384` |  | `41120293` |  |
| 9 | `27545868` |  | `9334631` |  |
| 10 | `26089649` |  | `16355392` | ✓ |

### Query 383

**Query:** Epidemiological disease burden from noncommunicable diseases is more prevalent in high economic settings.

**nDCG@10:** teacher=0.6309, student=0.0000, Δ=+0.6309

**Gold IDs:** 13770184

- Gold `13770184`: Global, regional, and national comparative risk assessment of 79 behavioural, environmental and occupational, and metabolic risks or clusters of risks, 1990–2015: a systematic analysis for the Global 

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `25451374` |  | `51972698` |  |
| 2 | `13770184` | ✓ | `25691878` |  |
| 3 | `456304` |  | `12428497` |  |
| 4 | `581832` |  | `8582337` |  |
| 5 | `10365749` |  | `3716075` |  |
| 6 | `51972698` |  | `15670968` |  |
| 7 | `24241932` |  | `22194407` |  |
| 8 | `22194407` |  | `13914633` |  |
| 9 | `28806780` |  | `39984099` |  |
| 10 | `8582337` |  | `22401061` |  |

### Query 934

**Query:** Perigenital skin is not the primary site of HIV acquisition.

**nDCG@10:** teacher=1.0000, student=0.3869, Δ=+0.6131

**Gold IDs:** 8563659

- Gold `8563659`: Persistence of HIV-1 Receptor-Positive Cells after HSV-2 Reactivation: A Potential Mechanism for Increased HIV-1 Acquisition

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `8563659` | ✓ | `29134911` |  |
| 2 | `43378932` |  | `5398179` |  |
| 3 | `24082820` |  | `20357868` |  |
| 4 | `13469921` |  | `21216726` |  |
| 5 | `21216726` |  | `8563659` | ✓ |
| 6 | `5398179` |  | `43378932` |  |
| 7 | `5735492` |  | `44737533` |  |
| 8 | `20357868` |  | `21274496` |  |
| 9 | `28821565` |  | `798152` |  |
| 10 | `46353045` |  | `5735492` |  |

### Query 121

**Query:** Antimicrobial agents are less effective due to the pressure of antimicrobial usage.

**nDCG@10:** teacher=1.0000, student=0.4307, Δ=+0.5693

**Gold IDs:** 31460499

- Gold `31460499`: Resistance to antimicrobials in humans and animals.

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `31460499` | ✓ | `4695107` |  |
| 2 | `40754510` |  | `24746892` |  |
| 3 | `3272084` |  | `36497180` |  |
| 4 | `14408200` |  | `31460499` | ✓ |
| 5 | `15983982` |  | `90756514` |  |
| 6 | `24746892` |  | `1234098` |  |
| 7 | `32159283` |  | `3272084` |  |
| 8 | `14290854` |  | `43165768` |  |
| 9 | `350542` |  | `4465735` |  |
| 10 | `45401535` |  | `14121786` |  |

### Query 841

**Query:** Natriuretic peptides protect against diabetes.

**nDCG@10:** teacher=1.0000, student=0.4307, Δ=+0.5693

**Gold IDs:** 15663829

- Gold `15663829`: Mendelian Randomization Study of B-Type Natriuretic Peptide and Type 2 Diabetes: Evidence of Causal Association from Population Studies

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `15663829` | ✓ | `8708082` |  |
| 2 | `27428509` |  | `28207326` |  |
| 3 | `34054472` |  | `16527698` |  |
| 4 | `9288638` |  | `15663829` | ✓ |
| 5 | `3912660` |  | `3912660` |  |
| 6 | `12451492` |  | `2533768` |  |
| 7 | `3825750` |  | `12451492` |  |
| 8 | `27449472` |  | `24157077` |  |
| 9 | `13448422` |  | `3127341` |  |
| 10 | `33960383` |  | `22545779` |  |

## Student tốt hơn nhiều nhất

### Query 955

**Query:** Pioneer factor OCT3/4 interacts with major chromatin remodeling factors.

**nDCG@10:** teacher=0.0000, student=0.8316, Δ=-0.8316

**Gold IDs:** 2078658, 30507607

- Gold `2078658`: Oct4 links multiple epigenetic pathways to the pluripotency network
- Gold `30507607`: An Oct4-Centered Protein Interaction Network in Embryonic Stem Cells

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `11011905` |  | `2078658` | ✓ |
| 2 | `4896726` |  | `11011905` |  |
| 3 | `23208167` |  | `42106119` |  |
| 4 | `751192` |  | `18998807` |  |
| 5 | `2151983` |  | `4896726` |  |
| 6 | `27134931` |  | `30507607` | ✓ |
| 7 | `19485243` |  | `14555750` |  |
| 8 | `7488455` |  | `13790144` |  |
| 9 | `18998807` |  | `11390393` |  |
| 10 | `11390393` |  | `2151983` |  |

### Query 795

**Query:** Mitochondria play a major role in apoptosis.

**nDCG@10:** teacher=0.3155, student=1.0000, Δ=-0.6845

**Gold IDs:** 8551160

- Gold `8551160`: Mitochondria: Dynamic Organelles in Disease, Aging, and Development

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `23403754` |  | `8551160` | ✓ |
| 2 | `25251625` |  | `23403754` |  |
| 3 | `935034` |  | `39381118` |  |
| 4 | `39381118` |  | `28249680` |  |
| 5 | `23887844` |  | `34439544` |  |
| 6 | `34439544` |  | `8654183` |  |
| 7 | `28249680` |  | `935034` |  |
| 8 | `8551160` | ✓ | `8425533` |  |
| 9 | `15836115` |  | `23887844` |  |
| 10 | `33667484` |  | `10698739` |  |

### Query 1018

**Query:** Rapid phosphotransfer rates are correlated with histidine kinase regulator specificity.

**nDCG@10:** teacher=0.3562, student=1.0000, Δ=-0.6438

**Gold IDs:** 11603066

- Gold `11603066`: Using Structural Information to Change the Phosphotransfer Specificity of a Two-Component Chemotaxis Signalling Complex

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `1225513` |  | `11603066` | ✓ |
| 2 | `20620012` |  | `22036571` |  |
| 3 | `26019505` |  | `25515662` |  |
| 4 | `22036571` |  | `25895285` |  |
| 5 | `25515662` |  | `23634484` |  |
| 6 | `11603066` | ✓ | `20620012` |  |
| 7 | `14328288` |  | `28651643` |  |
| 8 | `41325555` |  | `41325555` |  |
| 9 | `25895285` |  | `1225513` |  |
| 10 | `39859981` |  | `23974474` |  |

### Query 1164

**Query:** The G34R/V mutation creates a hypomethylated phenotype at the H3K36 histone.

**nDCG@10:** teacher=0.3869, student=1.0000, Δ=-0.6131

**Gold IDs:** 4455466

- Gold `4455466`: ZMYND11 links histone H3.3K36me3 to transcription elongation and tumour suppression

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `25254425` |  | `4455466` | ✓ |
| 2 | `11844791` |  | `4312169` |  |
| 3 | `42009630` |  | `3230361` |  |
| 4 | `4312169` |  | `13790144` |  |
| 5 | `4455466` | ✓ | `8267678` |  |
| 6 | `23195302` |  | `42009630` |  |
| 7 | `9791313` |  | `175735` |  |
| 8 | `8267678` |  | `406733` |  |
| 9 | `27134931` |  | `11844791` |  |
| 10 | `12588500` |  | `2722988` |  |

### Query 655

**Query:** Intra-cerebroventricular infusion of amyloid-β oligomers reduces expression of fibronectin type-III domain-containing protein 5 mRNA in mice hippocampi.

**nDCG@10:** teacher=0.4307, student=1.0000, Δ=-0.5693

**Gold IDs:** 57574395

- Gold `57574395`: Exercise-linked FNDC5/irisin rescues synaptic plasticity and memory defects in Alzheimer’s models

| Rank | Teacher doc | Correct? | Student doc | Correct? |
|---:|---|:---:|---|:---:|
| 1 | `4407385` |  | `57574395` | ✓ |
| 2 | `4459491` |  | `4407385` |  |
| 3 | `24989194` |  | `17101262` |  |
| 4 | `57574395` | ✓ | `4459491` |  |
| 5 | `4361990` |  | `31347396` |  |
| 6 | `10207180` |  | `24989194` |  |
| 7 | `37450671` |  | `4361990` |  |
| 8 | `15347087` |  | `5260382` |  |
| 9 | `26244918` |  | `18126445` |  |
| 10 | `7221410` |  | `37450671` |  |

