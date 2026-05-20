# Guarded Router Error Analysis
Evaluation set: `silver_labeled_test_gold.csv`, 3,081 rows from original cargo descriptions with single-big-class HS silver labels. Labels are silver labels, not human gold.
## direct_top1
- Top1 error rows: 52
- Main confusions:
  - 6: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 贱金属及其制品
  - 5: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 塑料及其制品；橡胶及其制品
  - 5: 光学、照相、电影、计量、检验、疗或外科用仪器及设备、精密仪器及设备；钟表；乐器；上述物品的零件、附件 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 3: 车辆、航空器、船舶及有关运输设备 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 3: 杂项制品 -> 塑料及其制品；橡胶及其制品
  - 3: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 杂项制品
  - 3: 塑料及其制品；橡胶及其制品 -> 纺织原料及纺织制品
  - 3: 塑料及其制品；橡胶及其制品 -> 化学工业及其相关工业的产品
- High-confidence examples:
  - row 3183, conf=0.991875, margin=0.986591: `JP-R50 STAINLESS STEEL PIPE MILL`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=贱金属及其制品; top3_hit=True
  - row 22765, conf=0.991055, margin=0.985444: `STEEL PIPE HEATER PARTS`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=贱金属及其制品; top3_hit=True
  - row 27923, conf=0.990501, margin=0.988467: `FOR 5 ITEM: WATER PUMP AIR DRYER STARTER TENSIONER ALTERNATOR`; gold=车辆、航空器、船舶及有关运输设备; pred=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; top3_hit=False
  - row 12369, conf=0.988784, margin=0.986184: `PLASTIC SIGN`; gold=杂项制品; pred=塑料及其制品；橡胶及其制品; top3_hit=True
  - row 7838, conf=0.973376, margin=0.958069: `LED CAR LIGHT`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=杂项制品; top3_hit=True
  - row 19652, conf=0.972068, margin=0.950302: `TOFU CAT LITTER`; gold=化学工业及其相关工业的产品; pred=植物产品; top3_hit=True

## topk_assist
- Top1 error rows: 184
- Main confusions:
  - 20: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 杂项制品
  - 11: 化学工业及其相关工业的产品 -> 矿产品
  - 11: 贱金属及其制品 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 10: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 贱金属及其制品
  - 9: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 车辆、航空器、船舶及有关运输设备
  - 9: 塑料及其制品；橡胶及其制品 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 7: 车辆、航空器、船舶及有关运输设备 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 5: 贱金属及其制品 -> 杂项制品
- High-confidence examples:
  - row 1037, conf=0.899977, margin=0.826403: `LED MODULE 模组`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=杂项制品; top3_hit=True
  - row 24552, conf=0.899977, margin=0.826403: `LED MODULE 模组`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=杂项制品; top3_hit=True
  - row 26404, conf=0.899977, margin=0.826403: `LED MODULE`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=杂项制品; top3_hit=True
  - row 21903, conf=0.876518, margin=0.770476: `LED DIDPLAY`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=杂项制品; top3_hit=True
  - row 16582, conf=0.861902, margin=0.763751: `HYPOXIC GENERATOR`; gold=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; pred=光学、照相、电影、计量、检验、疗或外科用仪器及设备、精密仪器及设备；钟表；乐器；上述物品的零件、附件; top3_hit=True
  - row 27589, conf=0.845734, margin=0.701242: `STEEL RACK`; gold=贱金属及其制品; pred=杂项制品; top3_hit=True

## manual_review
- Top1 error rows: 217
- Main confusions:
  - 24: 贱金属及其制品 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 18: 塑料及其制品；橡胶及其制品 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 10: 化学工业及其相关工业的产品 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 7: 车辆、航空器、船舶及有关运输设备 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 7: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 塑料及其制品；橡胶及其制品
  - 7: 杂项制品 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
  - 7: 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件 -> 化学工业及其相关工业的产品
  - 5: 纺织原料及纺织制品 -> 机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件
- High-confidence examples:
  - row 21617, conf=0.449526, margin=0.252271: `METAL CERAMIC LINERS`; gold=贱金属及其制品; pred=石料、石膏、水泥、石棉、云母及类似材料的制品；陶瓷产品；玻璃及其制品; top3_hit=True
  - row 19715, conf=0.448574, margin=0.370918: `BOOKS NCM : 4901`; gold=木浆及其他纤维状纤维素浆；回收（废碎）纸及纸板; pred=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; top3_hit=False
  - row 13721, conf=0.448255, margin=0.103832: `1.SPARE PARTS FOR BUS PU AIR DUCT R-L 6108D COMPLETE SET (8M) 2.SPARE PARTS FOR BUS PU AIR DUCT R-L 6108D COMPLETE SET (11.2M) 3.SPARE PARTS FOR BUS PU AIR DUCT & LUGGAGE RACK R-L 6108D COMPLETE SET (11.2M)`; gold=车辆、航空器、船舶及有关运输设备; pred=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; top3_hit=True
  - row 15959, conf=0.448202, margin=0.212912: `STACK CASE`; gold=贱金属及其制品; pred=生皮、皮革、毛皮及其制品；鞍具及挽具；旅游用品、手提包及类似容器；动物肠线; top3_hit=False
  - row 19563, conf=0.447491, margin=0.246418: `PIPE SYSTEM (PIPE CUNIFE, ELBOW, FLANGE, REDUCER) CONTRACT NO: TRAK/51/PDN/IV/2020/AL, DATE 16 April 2020 TRAK/55/PDN/IV/2020/AL, DATE 30 April 2020`; gold=贱金属及其制品; pred=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; top3_hit=True
  - row 19407, conf=0.447147, margin=0.295958: `FISHING LINE O/F:USD458`; gold=纺织原料及纺织制品; pred=机器、机械器具、电气设备及其零件；录音机及放声机、电视图像、声音的录制和重放设备及其零件、附件; top3_hit=True

