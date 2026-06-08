# 鏉垮潡 A 涓庢澘鍧?C 瀹炵幇缁嗚妭璇存槑

## 1. 鎬讳綋浣嶇疆

褰撳墠绯荤粺浠?TATR-v1.1-Fin 鐨勮〃鏍肩粨鏋勮瘑鍒粨鏋滀负鍩虹銆俆ATR 璐熻矗杈撳嚭琛ㄦ牸涓殑琛屻€佸垪銆佸崟鍏冩牸鍊欓€変互鍙婇儴鍒嗙粨鏋勫璞★紱鍦ㄦ鍩虹涓婏紝鏈枃杩涗竴姝ュ姞鍏ユ澘鍧?A 鍜屾澘鍧?C銆?
鏉垮潡 A 鐨勭洰鏍囨槸涓哄凡缁忚瘑鍒嚭鐨?cell 澧炲姞閲戣瀺璇箟瑙掕壊锛屼娇绯荤粺涓嶄粎鐭ラ亾涓€涓崟鍏冩牸鍦ㄥ摢閲岋紝杩樿兘鍒ゆ柇瀹冨湪閲戣瀺琛ㄦ牸涓壙鎷呬粈涔堣涔夊姛鑳姐€傛澘鍧?C 鐨勭洰鏍囨槸鍒╃敤宸叉湁缁撴瀯缁撴灉鍜屾澘鍧?A 鐨勮涔夎鑹诧紝瀵?column header銆乻panning cell銆乧olspan 绛夊鏉傝〃澶寸粨鏋勮繘琛岃ˉ鍏呮爣娉ㄥ拰椋庨櫓閲嶆帓搴忋€?
浜岃€呭湪鏁翠綋娴佺▼涓殑浣嶇疆濡備笅锛?
```text
TATR / MSF-B cell grid prediction
-> attach words to predicted cells
-> Module A: financial semantic role prediction
-> Module C: header / spanning / colspan refinement
-> final A+B+C structured output
```

鍏朵腑锛屾澘鍧?A 鏄涔夊寮烘ā鍧楋紱鏉垮潡 C 鏄鏉傜粨鏋勪慨姝ｆā鍧椼€傛澘鍧?A 涓嶇洿鎺ユ敼鍙?cell bbox锛屾澘鍧?C 涓昏涓?cell 鍜?spanning object 澧炲姞缁撴瀯灞炴€э紝涓嶉噸鏂拌缁?TATR銆?
## 2. 鏉垮潡 A锛氶噾铻嶈涔夎鑹插垎绫绘ā鍧?
### 2.1 璁捐鍔ㄦ満

TATR baseline 鐨勬牳蹇冭緭鍑烘槸琛ㄦ牸缁撴瀯锛屼緥濡?cell 鐨?bbox銆乺ow_id銆乧ol_id 绛夈€備絾鍦ㄩ噾铻嶈〃鏍间腑锛屼粎鏈夊嚑浣曠粨鏋勫苟涓嶈兘琛ㄨ揪鍗曞厓鏍肩殑閲戣瀺鍚箟銆備緥濡傦紝涓や釜鍗曞厓鏍煎彲鑳藉悓鏍蜂綅浜庤〃鏍间腑閮紝浣嗕竴涓槸璐㈠姟椤圭洰鍚嶇О锛屼竴涓槸閲戦锛涗竴涓《閮ㄥ崟鍏冩牸鍙兘鏄勾浠借〃澶达紝鍙︿竴涓彲鑳芥槸鍗曚綅璇存槑銆備负浜嗚绯荤粺鍏峰閲戣瀺璇箟鐞嗚В鑳藉姏锛屾澘鍧?A 瀵规瘡涓?cell 杩涜閲戣瀺璇箟瑙掕壊鍒嗙被銆?
鏉垮潡 A 褰撳墠瀹氫箟浜嗗叚绫昏鑹诧細

| 瑙掕壊 | 鍚箟 |
| --- | --- |
| header | 琛ㄥご銆佸勾浠姐€佹湡闂淬€佸垪璇存槑绛?header-like 鍗曞厓鏍?|
| item | 璐㈠姟椤圭洰鍚嶇О锛屼緥濡?Revenue銆丆ost of sales銆丄ssets 绛?|
| amount | 閲戦銆佹暟鍊笺€佺櫨鍒嗘瘮銆佽礋鏁扮瓑鏁板€煎瀷鍗曞厓鏍?|
| total | 姹囨€婚」锛屼緥濡?Total assets銆丯et income銆丼ubtotal 绛?|
| unit | 鍗曚綅璇存槑锛屼緥濡?in millions銆乸er share銆乨ollars 绛?|
| other | 涓嶅睘浜庝互涓婄被鍒殑鍏朵粬鍗曞厓鏍?|

杩欎簺瑙掕壊骞朵笉鏄?TATR 鍘熺敓杈撳嚭锛岃€屾槸鍦?TATR 鎴?GT cell 缁撴瀯涓婇澶栨瀯寤虹殑閲戣瀺璇箟灞傘€?
### 2.2 鐩稿叧浠ｇ爜鏂囦欢

鏉垮潡 A 鐨勪富瑕佸疄鐜颁綅浜庯細

```text
C:\Users\realxusun\Desktop\table_transformer\tatr_abc\src\module_a_fcsr
```

鏍稿績鏂囦欢濡備笅锛?
| 鏂囦欢 | 浣滅敤 |
| --- | --- |
| `role_rules.py` | 瀹氫箟瑙掕壊绫诲埆銆佸叧閿瘝瑙勫垯鍜屽急鏍囩鐢熸垚閫昏緫 |
| `build_role_dataset.py` | 灏?JSON 涓殑 cell 灞曞钩涓鸿缁冪敤 CSV锛屽苟鐢熸垚 weak role label |
| `features.py` | 鎻愬彇鏂囨湰妯″紡鐗瑰緛銆佷綅缃壒寰佸拰鍑犱綍鐗瑰緛 |
| `model.py` | 瀹氫箟 Char-CNN + MLP 铻嶅悎鍒嗙被妯″瀷 |
| `train_role_classifier.py` | 璁粌瑙掕壊鍒嗙被妯″瀷锛屽苟淇濆瓨妯″瀷銆佹棩蹇椼€佹寚鏍囧拰棰勬祴缁撴灉 |
| `run_role_ablation.py` | 杩愯涓嶅悓鐗瑰緛缁勫悎鐨勬秷铻嶅疄楠?|
| `attach_words_to_predictions.py` | 灏?FinTabNet.c word annotation 鍖归厤鍥?TATR 棰勬祴 cell |
| `predict_roles.py` | 浣跨敤璁粌濂界殑妯″瀷涓洪娴?cell 鐢熸垚 role 鍜?role_confidence |

### 2.3 杈撳叆涓庤緭鍑?
鏉垮潡 A 鍦ㄨ缁冮樁娈靛拰鎺ㄧ悊闃舵鐨勮緭鍏ョ暐鏈変笉鍚屻€?
璁粌闃舵杈撳叆鏄甫 cell 鐨勭粨鏋?JSON锛岄€氬父鏉ヨ嚜 GT converted annotation銆傛瘡鏉?table record 鍖呭惈锛?
```text
image_id
image_path
width / height
cells
```

姣忎釜 cell 鑷冲皯闇€瑕侊細

```text
cell_id
bbox
row_id
col_id
text
```

璁粌鏁版嵁鏋勯€犲悗浼氳灞曞钩鎴?CSV锛屾瘡涓€琛屽搴斾竴涓?cell銆傚瓧娈靛寘鎷細

```text
image_id
image_path
table_id
cell_id
text
bbox
row_id
col_id
max_row
max_col
image_width
image_height
role
```

鍏朵腑 `role` 鏄敱寮辩洃鐫ｈ鍒欒嚜鍔ㄧ敓鎴愮殑鏍囩銆?
鎺ㄧ悊闃舵杈撳叆鏄?TATR 鎴?B 妯″潡杈撳嚭鐨?prediction JSON銆傜敱浜?TATR 棰勬祴 cell 榛樿娌℃湁鏂囨湰锛屽洜姝ら渶瑕佸厛閫氳繃 `attach_words_to_predictions.py` 灏?FinTabNet.c 鐨?word annotation 鏍规嵁 bbox overlap 鍖归厤鍥?cell锛屽啀杩涜瑙掕壊棰勬祴銆?
鎺ㄧ悊闃舵杈撳嚭浠嶇劧鏄?JSON锛屽彧鏄湪姣忎釜 cell 涓柊澧炰袱涓瓧娈碉細

```text
role
role_confidence
```

绀轰緥锛?
```json
{
  "cell_id": "pred_0001",
  "bbox": [238.7, 1.1, 312.6, 14.8],
  "row_id": 0,
  "col_id": 1,
  "text": "2023",
  "role": "header",
  "role_confidence": 0.98
}
```

### 2.4 寮辩洃鐫ｆ爣绛剧敓鎴?
鏉垮潡 A 娌℃湁浣跨敤浜哄伐閫?cell 鏍囨敞鐨勯噾铻嶈鑹叉爣绛撅紝鑰屾槸浣跨敤瑙勫垯鑷姩鐢熸垚 weak labels銆傝閫昏緫浣嶄簬 `role_rules.py`銆?
寮辨爣绛捐鍒欐寜鐓т紭鍏堢骇渚濇鍒ゆ柇锛?
```text
unit -> total -> header -> amount -> item -> other
```

鍏蜂綋瑙勫垯濡備笅銆?
**1. unit**

濡傛灉 cell 浣嶄簬鍓嶅嚑琛岋紝骞朵笖鏂囨湰鍖呭惈鍗曚綅鍏抽敭璇嶏紝鍒欐爣璁颁负 `unit`銆傜浉鍏冲叧閿瘝鍖呮嫭锛?
```text
in millions
in thousands
thousands of dollars
millions of dollars
u.s. dollars
usd
dollars
shares
except per share
per share
```

浠ｇ爜涓檺鍒?`row_id <= 2`锛屽洜涓哄崟浣嶈鏄庨€氬父鍑虹幇鍦ㄨ〃鏍奸《閮ㄣ€?
**2. total**

濡傛灉鏂囨湰鍖呭惈姹囨€荤被鍏抽敭璇嶏紝鍒欐爣璁颁负 `total`銆傚叧閿瘝鍖呮嫭锛?
```text
total
subtotal
net income
net loss
total assets
total liabilities
total equity
total revenue
income before
operating income
gross profit
comprehensive income
```

**3. header**

濡傛灉 cell 浣嶄簬琛ㄦ牸鏈€鍓嶄袱琛岋紝鎴栧寘鍚?header 鐩稿叧鍏抽敭璇嶏紝鎴栨枃鏈槸骞翠唤褰㈠紡锛屽垯鏍囪涓?`header`銆傜浉鍏冲叧閿瘝鍖呮嫭锛?
```text
item
year
years
amount
balance
current
previous
period
as of
ended
months ended
years ended
december
january
quarter
```

骞翠唤鍒ゆ柇浣跨敤姝ｅ垯锛?
```text
(19|20)\d{2}
```

**4. amount**

濡傛灉鏂囨湰涓嶆槸鍗曠函骞翠唤锛屽苟涓斿寘鍚暟瀛楋紝鍚屾椂澶ч儴鍒嗗瓧绗﹀睘浜庢暟瀛椼€侀€楀彿銆佹嫭鍙枫€佺櫨鍒嗗彿銆佽揣甯佺鍙枫€佽礋鍙风瓑鏁板€煎瓧绗︼紝鍒欐爣璁颁负 `amount`銆?
瀹炵幇涓娇鐢ㄧ殑鏁板€煎瓧绗﹂泦鍚堜负锛?
```text
0123456789.,-()%$ 
```

褰撴枃鏈腑瀛樺湪鏁板瓧锛屼笖杩欎簺鏁板€肩浉鍏冲瓧绗︾殑姣斾緥澶т簬 0.7 鏃讹紝鍒ゅ畾涓洪噾棰濇垨鏁板€肩被 cell銆?
**5. item**

濡傛灉 cell 浣嶄簬宸︿晶鍒楀尯鍩燂紝鍗?`col_id <= 1`锛屼笖鏂囨湰鍖呭惈瀛楁瘝锛屽垯鏍囪涓?`item`銆傝繖鏄洜涓洪噾铻嶉」鐩悕绉伴€氬父鍑虹幇鍦ㄨ〃鏍煎乏渚с€?
**6. other**

鑻ヤ互涓婃潯浠跺潎涓嶆弧瓒筹紝鍒欐爣璁颁负 `other`銆?
杩欑寮辩洃鐫ｇ瓥鐣ョ殑浼樼偣鏄棤闇€棰濆浜哄伐鏍囨敞鍗冲彲鏋勫缓璁粌闆嗭紱缂虹偣鏄爣绛炬湰韬彲鑳藉瓨鍦ㄥ櫔澹帮紝鍥犳鍚庣画浣跨敤娣卞害瀛︿範妯″瀷瀛︿範鏇村钩婊戠殑瑙掕壊鍒ゅ埆杈圭晫銆?
### 2.5 鐗瑰緛璁捐

鏉垮潡 A 鐨勮緭鍏ョ壒寰佺敱涓ら儴鍒嗙粍鎴愶細

1. 瀛楃绾ф枃鏈簭鍒楋紝鐢ㄤ簬 Char-CNN銆?2. 鏁板€肩壒寰佸悜閲忥紝鐢ㄤ簬 MLP銆?
#### 2.5.1 瀛楃绾ф枃鏈簭鍒?
鏂囨湰鍒嗘敮浠?cell 鐨勫師濮嬫枃鏈负杈撳叆銆傝缁冩椂鏍规嵁璁粌闆嗘枃鏈瀯寤哄瓧绗﹁瘝琛細

```text
<pad> = 0
<unk> = 1
鍏朵粬瀛楃鎸夎缁冮泦鍑虹幇鎯呭喌鍔犲叆 vocab
```

姣忎釜 cell 鏂囨湰浼氳鎴柇鎴栬ˉ榻愬埌鍥哄畾闀垮害锛屽綋鍓?`max_text_len = 96`銆傚瓧绗﹀簭鍒楄閫佸叆 embedding 灞傦紝鍐嶇敱涓€缁村嵎绉綉缁滅紪鐮併€?
#### 2.5.2 鏂囨湰妯″紡鐗瑰緛

闄?Char-CNN 澶栵紝浠ｇ爜涓繕鎻愬彇浜嗕竴缁勬枃鏈ā寮忕壒寰侊紝浣滀负鏁板€肩壒寰佺殑涓€閮ㄥ垎锛?
| 鐗瑰緛 | 鍚箟 |
| --- | --- |
| text_len | 鏂囨湰闀垮害 |
| digit_ratio | 鏁板瓧瀛楃姣斾緥 |
| alpha_ratio | 瀛楁瘝瀛楃姣斾緥 |
| has_percent | 鏄惁鍖呭惈鐧惧垎鍙?|
| has_comma | 鏄惁鍖呭惈閫楀彿 |
| has_parentheses | 鏄惁鍖呭惈鎷彿 |
| has_negative_sign | 鏄惁鍖呭惈璐熷彿 |
| has_total_keyword | 鏄惁鍖呭惈 total 绫诲叧閿瘝 |
| has_unit_keyword | 鏄惁鍖呭惈 unit 绫诲叧閿瘝 |
| has_year | 鏄惁鍖呭惈骞翠唤 |
| is_empty | 鏄惁涓虹┖鏂囨湰 |

杩欎簺鐗瑰緛甯姪妯″瀷鏄惧紡鎹曟崏閲戣瀺琛ㄦ牸涓父瑙佺殑鏍煎紡妯″紡锛屼緥濡傞噾棰濋€氬父鏁板瓧姣斾緥楂橈紝鍗曚綅璇存槑鍖呭惈鍥哄畾鐭锛屾眹鎬婚」鍖呭惈 total 绫昏瘝姹囥€?
#### 2.5.3 浣嶇疆鐗瑰緛

浣嶇疆鐗瑰緛鎻忚堪 cell 鍦ㄨ〃鏍肩綉鏍间腑鐨勭浉瀵逛綅缃細

| 鐗瑰緛 | 鍚箟 |
| --- | --- |
| row_id | 琛岀紪鍙?|
| col_id | 鍒楃紪鍙?|
| row_norm | row_id / max_row |
| col_norm | col_id / max_col |
| is_top_area | 鏄惁浣嶄簬琛ㄦ牸椤堕儴 20% |
| is_left_area | 鏄惁浣嶄簬琛ㄦ牸宸︿晶 20% |
| is_right_area | 鏄惁浣嶄簬琛ㄦ牸鍙充晶 20% |

杩欎簺鐗瑰緛鍙嶆槧閲戣瀺琛ㄦ牸鐨勫竷灞€鍏堥獙锛歨eader 閫氬父鍦ㄩ《閮紝item 閫氬父鍦ㄥ乏渚э紝amount 閫氬父浣嶄簬涓彸渚с€?
#### 2.5.4 鍑犱綍鐗瑰緛

鍑犱綍鐗瑰緛鏉ヨ嚜 cell bbox锛屽苟鎸夊浘鍍忓楂樺綊涓€鍖栵細

| 鐗瑰緛 | 鍚箟 |
| --- | --- |
| x0_norm | bbox 宸﹁竟鐣屽綊涓€鍖栧潗鏍?|
| y0_norm | bbox 涓婅竟鐣屽綊涓€鍖栧潗鏍?|
| x1_norm | bbox 鍙宠竟鐣屽綊涓€鍖栧潗鏍?|
| y1_norm | bbox 涓嬭竟鐣屽綊涓€鍖栧潗鏍?|
| cell_width_norm | cell 瀹藉害 / image_width |
| cell_height_norm | cell 楂樺害 / image_height |
| cell_area_norm | cell 闈㈢Н / image_area |
| x_center_norm | cell 涓績鐐?x 鍧愭爣褰掍竴鍖?|
| y_center_norm | cell 涓績鐐?y 鍧愭爣褰掍竴鍖?|
| aspect_ratio | cell 瀹介珮姣?|

鍑犱綍鐗瑰緛鐢ㄤ簬鍖哄垎瀹借〃澶淬€侀暱鏂囨湰椤圭洰銆佺獎閲戦鍒椼€佸崟浣嶈鏄庤绛夌┖闂村舰鎬併€?
### 2.6 鐗瑰緛缁勫悎娑堣瀺

鏉垮潡 A 瀹炵幇浜嗗洓绉嶇壒寰佺粍鍚堬細

| feature_set | 浣跨敤鍐呭 |
| --- | --- |
| text | 鏂囨湰妯″紡鐗瑰緛 + Char-CNN 鏂囨湰鍒嗘敮 |
| text_position | 鏂囨湰鐗瑰緛 + 浣嶇疆鐗瑰緛 |
| text_geometry | 鏂囨湰鐗瑰緛 + 鍑犱綍鐗瑰緛 |
| full | 鏂囨湰鐗瑰緛 + 浣嶇疆鐗瑰緛 + 鍑犱綍鐗瑰緛 |

鎵€鏈夐厤缃兘浣跨敤 Char-CNN 缂栫爜 cell 鏂囨湰銆傚樊寮傚湪浜?MLP 鍒嗘敮涓緭鍏ョ殑鏁板€肩壒寰佹槸鍚﹀寘鍚?position 鍜?geometry銆?
### 2.7 妯″瀷缁撴瀯

鏉垮潡 A 浣跨敤 `CharCNNRoleClassifier`锛屽嵆 Char-CNN + MLP 铻嶅悎妯″瀷銆?
妯″瀷缁撴瀯濡備笅锛?
```text
cell text
-> character ids
-> character embedding
-> Conv1d(kernel=3)
-> ReLU
-> Conv1d(kernel=5)
-> ReLU
-> AdaptiveMaxPool1d(1)
-> text vector

numeric features
-> Linear
-> ReLU
-> Dropout
-> Linear
-> ReLU
-> numeric vector

concat(text vector, numeric vector)
-> Linear
-> ReLU
-> Dropout
-> Linear
-> role logits
-> softmax
```

褰撳墠涓昏瓒呭弬鏁颁负锛?
| 鍙傛暟 | 鍊?|
| --- | --- |
| char_emb_dim | 48 |
| text_channels | 96 |
| numeric_hidden | 64 |
| fusion_hidden | 128 |
| dropout | 0.2 |
| max_text_len | 96 |
| learning_rate | 1e-3 |
| batch_size | 64 |
| max epochs | 30 |
| patience | 8 |

褰?`numeric_dim > 0` 鏃讹紝妯″瀷浼氬惎鐢?numeric MLP锛涘惁鍒欎粎浣跨敤鏂囨湰 CNN 鍒嗘敮銆傛渶缁堣緭鍑虹淮搴︿负 6锛屽搴斿叚绫婚噾铻嶈涔夎鑹层€?
### 2.8 璁粌娴佺▼

璁粌鑴氭湰涓猴細

```text
src/module_a_fcsr/train_role_classifier.py
```

璁粌杩囩▼濡備笅锛?
1. 璇诲彇鐢?`build_role_dataset.py` 鐢熸垚鐨?CSV銆?2. 杩囨护 role 涓嶅湪鍏被瀹氫箟鍐呯殑鏁版嵁銆?3. 鎸?`table_id` 鍒掑垎璁粌闆嗐€侀獙璇侀泦鍜屾祴璇曢泦銆?4. 鏍规嵁璁粌闆嗘枃鏈瀯寤哄瓧绗﹁瘝琛ㄣ€?5. 鎻愬彇鏁板€肩壒寰侊紝骞剁敤璁粌闆嗗潎鍊煎拰鏍囧噯宸繘琛屾爣鍑嗗寲銆?6. 鏋勯€?PyTorch Dataset 鍜?DataLoader銆?7. 鍒濆鍖?Char-CNN + MLP 妯″瀷銆?8. 浣跨敤鍔犳潈浜ゅ弶鐔靛鐞嗙被鍒笉鍧囪　銆?9. 浣跨敤 Adam 浼樺寲鍣ㄨ缁冦€?10. 姣忎釜 epoch 鍦ㄩ獙璇侀泦涓婅绠?Accuracy銆丮acro-F1銆乄eighted-F1銆?11. 浠ラ獙璇侀泦 Macro-F1 浣滀负 early stopping 鍜?best checkpoint 閫夋嫨鏍囧噯銆?12. 鍦ㄦ祴璇曢泦涓婅绠楁渶缁堟寚鏍囥€?13. 淇濆瓨妯″瀷銆侀厤缃€佽缁冩棩蹇椼€佸垎绫绘姤鍛娿€佹贩娣嗙煩闃靛拰棰勬祴缁撴灉銆?
鏁版嵁鍒掑垎閲囩敤琛ㄦ牸绾у垝鍒嗭紝鑰屼笉鏄?cell 绾ч殢鏈哄垝鍒嗐€備篃灏辨槸璇达紝鍚屼竴寮犺〃涓殑 cell 涓嶄細鍚屾椂鍑虹幇鍦ㄨ缁冮泦鍜屾祴璇曢泦涓€傝繖涓€鐐瑰彲浠ラ檷浣庡悓琛ㄦ硠婕忛闄┿€?
绫诲埆涓嶅潎琛￠€氳繃 weighted cross entropy 澶勭悊銆傛瘡涓被鍒潈閲嶆牴鎹缁冮泦绫诲埆棰戞璁＄畻锛?
```text
weight_i = num_train_cells / (num_classes * count_i)
```

妯″瀷閫夋嫨浣跨敤 Macro-F1锛岃€屼笉鏄?Accuracy銆傚師鍥犳槸閲戣瀺璇箟瑙掕壊瀛樺湪绫诲埆涓嶅潎琛★紝渚嬪 amount 绫婚€氬父杩滃浜?unit 鎴?total 绫汇€侻acro-F1 瀵瑰皯鏁扮被鏇存晱鎰燂紝鏇撮€傚悎浣滀负瑙掕壊鍒嗙被浠诲姟鐨勬牳蹇冩寚鏍囥€?
### 2.9 鏃ュ織涓庡彲澶嶇幇杈撳嚭

姣忔璁粌浼氬垱寤轰竴涓嫭绔?run 鐩綍锛?
```text
experiments/module_a/runs/<timestamp>_<feature_set>
```

姣忎釜 run 涓繚瀛橈細

| 鏂囦欢 | 鍐呭 |
| --- | --- |
| config.json | 鏁版嵁銆佺壒寰併€佽秴鍙傛暟銆乴abel mapping 绛夐厤缃?|
| best_model.pt | 鏈€浣虫ā鍨嬫潈閲嶄笌 vocab銆佹爣鍑嗗寲鍙傛暟 |
| training_log.csv | 姣忎釜 epoch 鐨勮缁冨拰楠岃瘉鎸囨爣 |
| metrics.json | 娴嬭瘯闆嗘寚鏍?|
| classification_report.txt | sklearn 鍒嗙被鎶ュ憡 |
| confusion_matrix.csv | 娣锋穯鐭╅樀 |
| predictions.csv | 娴嬭瘯闆嗛€?cell 棰勬祴缁撴灉 |
| train_cells.csv / val_cells.csv / test_cells.csv | 鏁版嵁鍒掑垎鍚庣殑 cell |
| run_log.md | 绠€瑕佽繍琛屾棩蹇?|

浠ｇ爜涓篃鏀寔 wandb銆傚鏋滆繍琛屾椂鎸囧畾 `--use_wandb`锛岃剼鏈細灏濊瘯鍒濆鍖?wandb锛屽苟涓婁紶閰嶇疆銆佽缁冩棩蹇楀拰涓昏 artifact銆傚鏋?wandb 鍒濆鍖栧け璐ワ紝璁粌涓嶄細涓柇锛岃€屾槸璁板綍鍒?`run_log.md`銆?
### 2.10 鎺ㄧ悊娴佺▼

鎺ㄧ悊鍒嗕袱姝ャ€?
绗竴姝ユ槸鏂囨湰鎭㈠銆俆ATR 棰勬祴 cell 榛樿鏂囨湰涓虹┖锛屽洜姝や娇鐢細

```text
attach_words_to_predictions.py
```

璇ヨ剼鏈鍙?FinTabNet.c 鐨?`Structure.tar.gz` 涓殑 word annotation锛?
```text
FinTabNet.c-Structure/words/<image_id>_words.json
```

鐒跺悗鏍规嵁 word bbox 涓?cell bbox 鐨勯噸鍙犲叧绯伙紝鎶?word 鏂囨湰鎷兼帴鍥炲搴?cell銆?
绗簩姝ユ槸瑙掕壊棰勬祴銆備娇鐢細

```text
predict_roles.py
```

璇ヨ剼鏈姞杞?`best_model.pt`锛屾仮澶嶈缁冩椂淇濆瓨鐨勶細

```text
vocab
label_to_id
numeric_mean
numeric_std
feature_set
max_text_len
model state_dict
```

鐒跺悗瀵规瘡涓?cell锛?
1. 鏋勯€犱笌璁粌闃舵涓€鑷寸殑 row 鐗瑰緛銆?2. 瀵规枃鏈仛瀛楃缂栫爜銆?3. 鎻愬彇骞舵爣鍑嗗寲鏁板€肩壒寰併€?4. 鍓嶅悜鎺ㄧ悊寰楀埌 logits銆?5. softmax 寰楀埌鍚勭被姒傜巼銆?6. 鍙栨渶澶ф鐜囩被鍒綔涓?`role`銆?7. 灏嗘渶澶ф鐜囧啓涓?`role_confidence`銆?
杈撳嚭 JSON 浼氫繚鐣欏師濮?cell 缁撴瀯锛屽悓鏃跺鍔犺鑹插瓧娈碉紝渚涘悗缁ā鍧?C 浣跨敤銆?
### 2.11 涓庢暣浣撶郴缁熺殑鍏崇郴

鏉垮潡 A 鐨勮緭鍑轰笉浼氱洿鎺ヤ慨鏀?cell bbox锛屼篃涓嶄細鐩存帴鏀瑰彉 row_id 鎴?col_id銆傚畠鐨勪綔鐢ㄦ槸涓烘瘡涓?cell 鎻愪緵閲戣瀺璇箟鏍囩锛屼娇鍚庣画妯″潡鍙互鍒╃敤璇箟淇℃伅杩涜缁撴瀯鍒ゆ柇銆?
鍦ㄥ綋鍓?A+B+C 娴佺▼涓紝A 鐨勮鑹蹭俊鎭富瑕佹湇鍔′簬锛?
1. 鏍囪 header-like cells銆?2. 鍖哄垎 unit 琛岋紝閬垮厤鎶婂崟浣嶈鏄庤鍒や负鏅€?header銆?3. 璇嗗埆 amount / item / total 绛?data-like cells锛屽府鍔?C 鍒ゆ柇鏌愪釜 spanning 鍊欓€夋槸鍚︽洿鍍忕湡瀹炶〃澶寸粨鏋勩€?4. 鎻愪緵鍙В閲婄殑閲戣瀺璇箟杈撳嚭锛屼娇鏈€缁堣〃鏍肩粨鏋滀笉浠呮湁缁撴瀯锛岃繕鏈夎涔夊眰銆?
### 2.12 褰撳墠瀹炵幇鐨勮竟鐣?
鏉垮潡 A 褰撳墠鏄急鐩戠潱璁粌锛屼笉鏄汉宸ユ爣娉ㄨ缁冦€傚洜姝わ紝瀹冪殑鎬ц兘鍙楄鍒欐爣绛捐川閲忓奖鍝嶃€傝鍒欏彲蹇€熸瀯閫犺缁冮泦锛屼絾鍙兘鎶婁竴浜涘鏉?header銆佹爣棰樸€佸崟浣嶈鏄庢垨椤圭洰鍚嶆贩娣嗐€傚綋鍓嶆ā鍨嬭櫧鐒朵娇鐢ㄦ繁搴﹀涔犳柟娉曞涔犲急鏍囩鍒嗗竷锛屼絾骞朵笉鑳藉畬鍏ㄦ秷闄ゅ急鏍囩鍣０銆?
姝ゅ锛孉 鐨勯娴嬩緷璧栨枃鏈仮澶嶈川閲忋€傚鏋?TATR 棰勬祴 cell 涓?word annotation 瀵归綈涓嶄匠锛宑ell 鏂囨湰鎭㈠閿欒鎴栦负绌猴紝瑙掕壊棰勬祴涔熶細鍙楀埌褰卞搷銆傚洜姝?A 鏇撮€傚悎浣滀负璇箟澧炲己涓庤緟鍔╀慨姝ｆā鍧楋紝鑰屼笉鏄崟鐙壙鎷呯粨鏋勮瘑鍒换鍔°€?
## 3. 鏉垮潡 C锛氬鏉傝〃澶翠笌璺ㄨ璺ㄥ垪缁撴瀯淇妯″潡

### 3.1 璁捐鍔ㄦ満

閲戣瀺琛ㄦ牸缁忓父瀛樺湪澶氱骇琛ㄥご銆佽法鍒楁爣棰樸€佽法琛屽崟浣嶈鏄庛€佸勾浠藉垎缁勭瓑澶嶆潅缁撴瀯銆俆ATR 鍙互杈撳嚭鍩虹 cell grid锛屼篃鍙兘杈撳嚭涓€浜?column header 鎴?spanning cell 鐩稿叧瀵硅薄锛屼絾杩欎簺缁撴瀯瀵硅薄鍦ㄩ噾铻嶈〃鏍间腑瀹规槗鍑虹幇涓ょ被闂锛?
1. 杩囧害杩囨护浼氭崯澶遍珮缃俊鐨?raw TATR spanning/header 缁撴灉銆?2. 鍗曠函渚濊禆鍑犱綍瑙勫垯瀹规槗鎶婃櫘閫氭暟鎹尯鍩熻鍒や负澶嶆潅琛ㄥご缁撴瀯銆?
鍥犳锛屾澘鍧?C 鐨勫疄鐜板師鍒欐槸锛氫繚鐣欓珮缃俊 raw TATR 缁撴瀯缁撴灉锛屼笉婵€杩涘垹闄わ紱鍦ㄦ鍩虹涓婂埄鐢ㄦā鍧?A 鐨勮涔夎鑹插 spanning 鍊欓€夎繘琛岄闄╄瘎浼板拰 re-ranking銆?
C 鐨勭洰鏍囦笉鏄噸鏂拌缁冧竴涓粨鏋勬娴嬫ā鍨嬶紝鑰屾槸鍦ㄥ凡鏈夐娴嬬粨鏋滀笂澧炲姞缁撴瀯灞炴€э細

```text
is_column_header
header_level
colspan
col_start
col_end
has_spanning_evidence
spanning_annotations
semantic_risk
```

### 3.2 鐩稿叧浠ｇ爜鏂囦欢

鏉垮潡 C 鐨勪富瑕佸疄鐜颁綅浜庯細

```text
C:\Users\realxusun\Desktop\table_transformer\tatr_abc\src\module_c_sg_hssr
```

鏍稿績鏂囦欢濡備笅锛?
| 鏂囦欢 | 浣滅敤 |
| --- | --- |
| `build_raw_tatr_baseline.py` | 浠?raw TATR objects 涓瀯閫?header/spanning baseline |
| `refine_headers.py` | 鏉垮潡 C 涓婚€昏緫锛屽 header銆乻panning銆乧olspan 杩涜淇鍜屾爣娉?|
| `evaluate_headers.py` | 璇勪及 header銆乧olspan銆乻panning annotation |
| `visualize_headers.py` | 鍙鍖?header / spanning 缁撴灉 |

鍏朵腑锛宍refine_headers.py` 鏄?C 鐨勬牳蹇冨疄鐜般€?
### 3.3 杈撳叆涓庤緭鍑?
鏉垮潡 C 鐨勮緭鍏ユ槸宸茬粡缁忚繃 B 鍜?A 澶勭悊鐨?prediction JSON銆傛瘡涓?record 涓渶瑕佸寘鍚細

```text
image_id
width
height
cells
raw_objects
```

鍏朵腑 `cells` 鏉ヨ嚜 cell grid 棰勬祴锛屽苟涓旀渶濂藉凡缁忕敱 A 鍔犲叆锛?
```text
role
role_confidence
```

`raw_objects` 鏄?TATR 鍘熷缁撴瀯鍊欓€夛紝C 涓昏浣跨敤鍏朵腑涓夌被 label锛?
```text
table column
table column header
table spanning cell
```

鍦ㄤ唬鐮佷腑瀹冧滑瀵瑰簲锛?
```text
LABEL_COL
LABEL_COL_HEADER
LABEL_SPANNING
```

C 鐨勮緭鍑轰粛鐒舵槸 prediction JSON锛屼絾浼氫负 cell 澧炲姞缁撴瀯瀛楁锛屽苟鍦?record 绾у埆澧炲姞 spanning annotations 鍜?module_c summary銆?
姣忎釜 cell 鏂板瀛楁鍖呮嫭锛?
```text
is_column_header
header_level
colspan
col_start
col_end
has_spanning_evidence
```

姣忎釜 record 鏂板锛?
```text
spanning_annotations
module_c
```

`spanning_annotations` 涓瘡涓?span 鍖呮嫭锛?
```text
span_id
bbox
score
semantic_support
semantic_reason
final_score
semantic_risk
colspan
col_start
col_end
row_start
row_end
source
```

### 3.4 鍒楀尯闂存瀯閫?
C 棣栧厛闇€瑕佺煡閬撹〃鏍肩殑鍒楄竟鐣岋紝鐢ㄤ簬鎺ㄦ柇鏌愪釜 box 瑕嗙洊浜嗗嚑鍒椼€傝閫昏緫鐢?`column_intervals(record)` 瀹炵幇銆?
浼樺厛浣跨敤 `raw_objects` 涓殑 column object锛?
```text
label == LABEL_COL
area(bbox) > 1
```

杩欎簺 column objects 浼氭寜 x center 浠庡乏鍒板彸鎺掑簭锛屽苟琚紪鍙蜂负 0, 1, 2, ...

濡傛灉 raw column object 涓嶅瓨鍦紝鍒欓€€鍖栦负浠庨娴?cells 涓及璁″垪鍖洪棿锛?
1. 鎵惧埌鏈€澶?`col_id`銆?2. 瀵规瘡涓?col_id锛屾敹闆嗚鍒楁墍鏈?cells銆?3. 鍙栬繖浜?cells 鐨?x0 鏈€灏忓€笺€亁1 鏈€澶у€硷紝浠ュ強 y0/y1 鑼冨洿锛屾瀯閫犺鍒楃殑杩戜技 bbox銆?
杩欐牱鍗充娇缂哄皯 raw column objects锛孋 浠嶇劧鍙互鍩轰簬 cell grid 鎺ㄦ柇鍒楄寖鍥淬€?
### 3.5 璇箟 header 琛屾帹鏂?
璇箟 header 琛岀敱 `infer_header_rows(record)` 鎺ㄦ柇銆傝鍑芥暟缁撳悎涓ょ被淇℃伅锛?
1. raw TATR column header boxes銆?2. A 棰勬祴鍑虹殑 cell role銆?
棣栧厛锛屼唬鐮佸彇鍑?raw header boxes锛?
```text
label == LABEL_COL_HEADER
```

鐒跺悗鎸?`row_id` 瀵?cells 鍒嗙粍銆侰 鍙€冭檻鍓嶅嚑琛岋紝浠ｇ爜涓檺鍒讹細

```text
row_id <= 4
```

瀵逛簬姣忎竴琛岋紝缁熻锛?
```text
header_ratio = header cells / total cells
unit_ratio = unit cells / total cells
amount_ratio = amount cells / total cells
item_ratio = item cells / total cells
total_ratio = total cells / total cells
raw_ratio = cells overlapping raw header boxes / total cells
data_like_ratio = amount_ratio + item_ratio + total_ratio
```

鍒ゆ柇閫昏緫濡備笅锛?
1. 濡傛灉涓€琛屼腑 unit_ratio >= 0.5锛屽垯璺宠繃銆傝繖鏄负浜嗛伩鍏嶆妸鍗曚綅璇存槑琛岃鏍囦负 header銆?2. 濡傛灉 data_like_ratio >= 0.5 涓?header_ratio < 0.4锛屽垯璺宠繃銆傝繖鏄负浜嗛伩鍏嶆妸鏁版嵁琛岃鏍囦负 header銆?3. 濡傛灉 header_ratio >= 0.35锛屽垯璁や负璇ヨ鍏锋湁璇箟 header 鏀寔銆?4. 濡傛灉 raw_ratio >= 0.6 涓?data_like_ratio < 0.5锛屼篃璁や负璇ヨ鍏锋湁 raw TATR header 鏀寔銆?
濡傛灉娌℃湁浠讳綍 header rows锛屽垯杩斿洖绌洪泦鍚堛€傚惁鍒欒繑鍥炴帹鏂嚭鐨?header row set銆?
杩欎竴璁捐浣撶幇浜?C 鐨勬牳蹇冩€濇兂锛氫笉鏄彧鐪嬪嚑浣曚綅缃紝涔熶笉鏄彧鐪嬭涔夎鑹诧紝鑰屾槸缁撳悎 raw TATR 缁撴瀯璇佹嵁鍜?A 鐨勮涔夎瘉鎹€?
### 3.6 raw TATR header 淇濈暀绛栫暐

鍦ㄦ渶缁?`refine_record(record)` 涓紝C 骞舵病鏈夌洿鎺ョ敤 semantic_header_rows 鏇挎崲 raw TATR header锛岃€屾槸浣跨敤锛?
```text
raw_header_rows = raw_tatr_header_rows(record)
output_header_rows = raw_header_rows
```

涔熷氨鏄锛屾渶缁堣緭鍑?header rows 浼樺厛淇濈暀 raw TATR 鐨?header 鍒ゆ柇銆傚彧鏈夊湪鏌愪簺杈呭姪鍒ゆ柇涓紝鎵嶄娇鐢?semantic_header_rows銆?
杩欎竴鐐瑰緢閲嶈锛屽洜涓哄墠鏈熷疄楠屽彂鐜?raw TATR / B 鍦?header 鍒ゆ柇涓婂凡缁忓緢寮恒€傚鏋滅洿鎺ヨ A 鐨?role 瑕嗙洊 raw header锛屽彲鑳藉紩鍏ラ澶栭敊璇€傚洜姝ゅ綋鍓?C 閲囩敤鐨勬槸鈥減reserve raw TATR header then semantic fallback鈥濈殑淇濆畧绛栫暐銆?
鍦?record 鐨?`module_c` 瀛楁涓細淇濆瓨锛?
```text
header_strategy = "preserve_raw_tatr_header_then_semantic_fallback"
raw_header_rows
semantic_header_rows
header_rows
```

杩欎娇寰楄緭鍑虹粨鏋滃彲瑙ｉ噴锛屼篃渚夸簬鍚庣画鍒嗘瀽 raw 缁撴瀯璇佹嵁鍜岃涔夎瘉鎹槸鍚︿竴鑷淬€?
### 3.7 colspan 鎺ㄦ柇

C 浣跨敤鍒楀尯闂存帹鏂竴涓?box 瑕嗙洊浜嗗灏戝垪銆傛牳蹇冨嚱鏁颁负锛?
```text
infer_colspan_from_box(box, cols)
```

瀵规瘡涓?column bbox锛屽垽鏂鍒楁槸鍚﹁鐩爣 box 瑕嗙洊銆傝鐩栨潯浠跺寘鎷袱绉嶏細

1. 璇ュ垪涓績鐐硅惤鍦?box 鐨勬í鍚戣寖鍥村唴锛屽厑璁?2 鍍忕礌瀹瑰樊銆?2. box 涓庤鍒楃殑姘村钩 overlap 鍗犺鍒楀搴﹁秴杩?0.35銆?
濡傛灉涓€涓?box 瑕嗙洊澶氫釜鍒楋紝鍒欙細

```text
colspan = 瑕嗙洊鍒楁暟閲?col_start = 鏈€灏忚鐩栧垪缂栧彿
col_end = 鏈€澶ц鐩栧垪缂栧彿
```

濡傛灉娌℃湁瑕嗙洊浠讳綍鍒楋紝鍒欓粯璁わ細

```text
colspan = 1
col_start = 0
col_end = 0
```

瀵逛簬鏅€?cell锛孋 榛樿鍙湪璇?cell 鏈?spanning evidence 鏃舵墠鎶?colspan 鍐欎负澶т簬 1锛涘惁鍒欎繚瀹堣涓?1銆?
### 3.8 spanning annotation 鏋勯€?
spanning annotation 鐢?`build_spanning_annotations(record, cols, header_rows)` 鏋勯€犮€?
鍑芥暟閬嶅巻 raw_objects 涓殑 spanning object锛?
```text
label == LABEL_SPANNING
```

骞惰繘琛屼互涓嬭繃婊ゅ拰璁＄畻锛?
1. 璇诲彇 raw object score銆?2. 濡傛灉 score < 0.2锛屽垯涓㈠純銆?3. 鏍规嵁 box 瑕嗙洊鐨勫垪鍖洪棿鎺ㄦ柇 colspan銆乧ol_start銆乧ol_end銆?4. 濡傛灉 colspan <= 1锛屽垯涓㈠純锛屽洜涓哄畠涓嶆瀯鎴愯法鍒楃粨鏋勩€?5. 鏍规嵁 box 涓?cells 鐨勯噸鍙犲叧绯昏绠楄涔夋敮鎸佸垎鏁般€?6. 寰楀埌 final_score = raw score + semantic_support銆?7. 鏍规嵁 raw score 鍜?semantic support 鍒ゆ柇椋庨櫓绛夌骇銆?8. 濡傛灉 raw score >= 0.8 鎴?final_score >= 0.35锛屽垯淇濈暀璇?span銆?
淇濈暀鏉′欢鍒绘剰淇濆畧锛氶珮缃俊 raw TATR spanning object 涓嶄細鍥犱负璇箟鏀寔涓嶈冻鑰岃婵€杩涘垹闄わ紱浣庣疆淇?span 闇€瑕佽涔夋敮鎸佹墠鑳戒繚鐣欍€?
### 3.9 璇箟鏀寔鍒嗘暟

璇箟鏀寔鍒嗘暟鐢?`semantic_span_support(record, box, header_rows)` 璁＄畻銆?
棣栧厛鎵惧嚭涓?spanning box 閲嶅彔鐨?touched cells銆傞噸鍙犳潯浠朵负锛?
```text
overlap_ratio(cell_box, span_box) > 0.35
or
overlap_ratio(span_box, cell_box) > 0.2
```

鐒跺悗缁熻 touched cells 涓殑瑙掕壊姣斾緥锛?
```text
header_like = role == header
unit_like = role == unit
data_like = role in {amount, item, total}
```

璇箟鏀寔鍒嗘暟瑙勫垯濡備笅锛?
| 鏉′欢 | 鍒嗘暟鍙樺寲 | 鍘熷洜 |
| --- | --- | --- |
| span 瑕嗙洊 header rows | +0.25 | overlaps_header_rows |
| touched cells 涓?header 姣斾緥 >= 0.3 | +0.35 | header_role_support |
| touched cells 涓?unit 姣斾緥 >= 0.5 | -0.25 | mostly_unit |
| touched cells 涓?data_like 姣斾緥 >= 0.75 涓斾笉瑕嗙洊 header rows | -0.35 | mostly_data_like |

鏈€缁?semantic_support 琚檺鍒跺湪锛?
```text
[-0.5, 0.75]
```

鍚屾椂淇濆瓨 `semantic_reason`锛屼緥濡傦細

```text
overlaps_header_rows,header_role_support
mostly_data_like
neutral
```

杩欑璁捐浣?C 涓嶅彧鏄粰鍑虹粨鏋滐紝杩樿兘瑙ｉ噴涓轰粈涔堟煇涓?spanning object 琚涓哄彲闈犳垨鏈夐闄┿€?
### 3.10 椋庨櫓绛夌骇

椋庨櫓绛夌骇鐢?`risk_level(score, semantic_support)` 缁欏嚭銆?
鍏堣绠楋細

```text
final_score = raw score + semantic_support
```

鐒跺悗鎸変互涓嬭鍒欏垎绾э細

| 鏉′欢 | 椋庨櫓绛夌骇 |
| --- | --- |
| raw score >= 0.8 | low |
| final_score >= 0.65 | low |
| final_score >= 0.45 | medium |
| otherwise | high |

杩欓噷鐨勯€昏緫浣撶幇浜嗏€滀繚鐣欓珮缃俊 raw TATR spanning鈥濈殑鍘熷垯銆傚嵆浣胯涔夋敮鎸佷笉寮猴紝鍙 raw score 瓒冲楂橈紝椋庨櫓浠嶇劧鏍囦负 low銆?
### 3.11 cell 灞炴€ф洿鏂?
鍦?`refine_record(record)` 涓紝C 浼氶亶鍘嗘瘡涓?cell锛屽苟鏇存柊浠ヤ笅瀛楁锛?
```text
is_column_header
header_level
colspan
col_start
col_end
has_spanning_evidence
```

鍏蜂綋杩囩▼濡備笅锛?
1. 鍒ゆ柇璇?cell 鏄惁灞炰簬 column header銆?   - 濡傛灉 raw_header_rows 瀛樺湪锛屽垯浣跨敤 raw TATR header box 涓?cell box 鐨?overlap 鍒ゆ柇銆?   - 鍚﹀垯浣跨敤 output_header_rows 鍒ゆ柇銆?2. 鍒ゆ柇璇?cell 鏄惁鏈?spanning evidence銆?   - 濡傛灉 cell bbox 涓庝换涓€ spanning annotation 鐨?IoU > 0.35锛屾垨 overlap_ratio > 0.6锛屽垯璁や负鏈?spanning evidence銆?3. 鏍规嵁 cell bbox 鎺ㄦ柇 colspan銆乧ol_start銆乧ol_end銆?4. 濡傛灉 cell 鏈?spanning evidence 浣嗚嚜韬帹鏂?colspan < 2锛屽垯灏濊瘯浣跨敤鏈€閲嶅彔鐨?spanning box 閲嶆柊鎺ㄦ柇 colspan銆?5. 濡傛灉娌℃湁 spanning evidence锛屽垯鏈€缁?`colspan` 淇濆畧璁句负 1銆?
鍥犳锛孋 涓嶄細闅忔剰鎶婃櫘閫?cell 鏀规垚璺ㄥ垪 cell銆傚彧鏈夊瓨鍦?spanning object 鏀寔鏃讹紝鎵嶅厑璁?cell colspan 澶т簬 1銆?
### 3.12 record 绾?summary

姣忎釜 record 浼氭柊澧?`module_c` 瀛楁锛岀敤浜庝繚瀛?C 鐨勫鐞嗘憳瑕侊細

```json
{
  "header_rows": [0, 1],
  "semantic_header_rows": [0, 1],
  "raw_header_rows": [0, 1],
  "header_strategy": "preserve_raw_tatr_header_then_semantic_fallback",
  "num_columns": 6,
  "num_column_header_cells": 12,
  "num_colspan_cells": 2,
  "num_spanning_annotations": 1,
  "num_high_risk_spans": 0,
  "num_medium_risk_spans": 0,
  "num_low_risk_spans": 1
}
```

鏁翠釜鏂囦欢绾у埆杩樺彲浠ヨ緭鍑?summary锛屽寘鍚細

```text
tables
column_header_cells
colspan_cells
spanning_annotations
high_risk_spans
medium_risk_spans
low_risk_spans
```

杩欓儴鍒嗕俊鎭敤浜庤皟璇曘€佺粺璁″拰瀹為獙鎶ュ憡銆?
### 3.13 C 鐨勮瘎浼版柟寮?
鏉垮潡 C 鐨勮瘎浼拌剼鏈负锛?
```text
evaluate_headers.py
```

璇ヨ剼鏈瘎浼颁笁绫诲唴瀹癸細

1. column header 鍒ゆ柇銆?2. cell-level colspan 鍒ゆ柇銆?3. spanning annotation 妫€娴嬨€?
璇勪及鏃跺厛鏍规嵁 GT record 涓殑 raw header / spanning objects锛屼负 GT cells 鏋勯€狅細

```text
gt_is_column_header
gt_colspan
```

鐒跺悗浣跨敤缁熶竴鐨?cell greedy matching锛屽湪 IoU >= 0.5 鐨?matched cell 涓婃瘮杈冿細

```text
pred is_column_header vs gt_is_column_header
pred colspan vs gt_colspan
```

瀵逛簬 spanning annotations锛屽垯鐩存帴灏?GT spanning objects 涓?predicted spanning_annotations 鍋?IoU 鍖归厤锛岄槇鍊煎悓鏍蜂负 0.5锛屽苟璁＄畻锛?
```text
Spanning Precision
Spanning Recall
Spanning F1
Spanning TP / FP / FN
Spanning Colspan Accuracy
```

杩欑璇勪及鏂瑰紡涓庢櫘閫?cell-level 鎸囨爣涓嶅悓锛屽洜涓?C 鍏虫敞鐨勬槸澶嶆潅缁撴瀯灞炴€э紝鑰屼笉鏄櫘閫?cell bbox 妫€娴嬫湰韬€?
### 3.14 涓庢ā鍧?A 鐨勫叧绯?
鏉垮潡 C 浣跨敤 A 鐨勮緭鍑猴紝浣嗗苟涓嶇洸鐩浉淇?A 鐨勯娴嬨€侫 鐨?`role` 涓昏鍙備笌涓ゅ锛?
1. 鍦?`infer_header_rows` 涓垽鏂竴琛屾槸鍚﹁涔変笂鍍?header銆?2. 鍦?`semantic_span_support` 涓垽鏂竴涓?spanning object 鏄惁瑕嗙洊 header-like銆乽nit-like 鎴?data-like cells銆?
C 鐨勬渶缁?header 杈撳嚭浠嶇劧浼樺厛淇濈暀 raw TATR header 缁撴灉锛汚 鐨勮涔変俊鎭富瑕佺敤浜庨闄╁垎鏋愬拰 re-ranking锛岃€屼笉鏄洿鎺ヨ鐩栧師缁撴瀯銆?
杩欑璁捐姣斺€滅洿鎺ョ敤 role=header 鐨?cell 褰撲綔琛ㄥご鈥濇洿淇濆畧锛屼篃鏇寸鍚堝綋鍓嶅疄楠岀粨鏋滐細raw TATR/B 鐨?header 鍒ゆ柇宸茬粡寰堝己锛岃涔夎鑹叉洿閫傚悎浣滀负杈呭姪璇佹嵁銆?
### 3.15 褰撳墠瀹炵幇鐨勮竟鐣?
鏉垮潡 C 褰撳墠鏄鍒欎笌璇箟 re-ranking 缁撳悎鐨勫悗澶勭悊妯″潡锛屼笉鏄鍒扮璁粌鐨勭缁忕綉缁滄ā鍧椼€傚洜姝ゅ畠鐨勬晥鏋滀緷璧栦笁涓緭鍏ヨ川閲忥細

1. raw TATR objects 鏄惁鍖呭惈杈冨彲闈犵殑 column / column header / spanning cell 鍊欓€夈€?2. B 杈撳嚭鐨?cell grid 鏄惁瓒冲绋冲畾銆?3. A 鐨?role 棰勬祴鏄惁鍑嗙‘銆?
褰撳墠 C 鍦?spanning precision 鍜?spanning F1 涓婃湁涓€瀹氭彁鍗囷紝浣嗗苟涓嶈兘淇濊瘉鎵€鏈夊鏉傜粨鏋勬寚鏍囧悓鏃舵彁鍗囥€傚挨鍏舵槸 colspan accuracy 鍦ㄤ笉鍚岃瘎浼板彛寰勪笅鍙兘鍑虹幇娉㈠姩锛屽洜姝ゅ湪璁烘枃琛ㄨ堪涓簲閬垮厤璇?C 鈥滃叏闈㈡彁鍗囧鏉傜粨鏋勮瘑鍒€濓紝鏇翠弗璋ㄧ殑琛ㄨ堪鏄細

```text
妯″潡 C 鍦ㄤ繚鐣欓珮缃俊 raw TATR header 缁撴灉鐨勫熀纭€涓婏紝寮曞叆閲戣瀺璇箟瑙掕壊浣滀负杈呭姪璇佹嵁锛屽 spanning cell 鍊欓€夎繘琛岄闄╄瘎浼板拰閲嶆帓搴忥紝浠庤€屾敼鍠勯儴鍒?spanning candidate 鐨?precision / F1锛涗絾 colspan 缁嗙矑搴﹀睘鎬т粛闇€杩涗竴姝ヤ紭鍖栥€?```

## 4. A 涓?C 鐨勮仈鍚堟剰涔?
鏉垮潡 A 鍜屾澘鍧?C 鐨勫叧绯诲彲浠ユ鎷负锛?
```text
A 鎻愪緵 cell-level 閲戣瀺璇箟
C 鍒╃敤璇箟淇℃伅瑙ｉ噴鍜屼慨姝ｅ鏉傜粨鏋?```

濡傛灉娌℃湁 A锛孋 鍙兘渚濊禆 raw TATR score 鍜屽嚑浣?overlap锛屽緢闅惧尯鍒嗕竴涓法鍒?box 鏄湡瀹炶〃澶淬€佸崟浣嶈鏄庤繕鏄暟鎹尯鍩熴€傚姞鍏?A 鍚庯紝C 鍙互鍒ゆ柇涓€涓?spanning candidate 鏄惁瑕嗙洊 header-like cells锛屾槸鍚︿富瑕佽鐩?amount/item/total 绛?data-like cells锛屾垨鑰呮槸鍚︿富瑕佽鐩?unit cells銆?
鍥犳锛孉 鍜?C 鐨勭粍鍚堜环鍊间笉瀹屽叏浣撶幇鍦ㄦ櫘閫?Cell F1 涓婏紝鑰屼綋鐜板湪涓や釜灞傞潰锛?
1. 杈撳嚭鏇翠赴瀵岋細鏈€缁堣〃鏍间笉浠呭寘鍚?bbox 鍜岃鍒楃粨鏋勶紝杩樺寘鍚噾铻嶈涔夎鑹层€乭eader 鏍囪銆乧olspan銆乻panning annotation 鍜岄闄╃瓑绾с€?2. 缁撴瀯鏇村彲瑙ｉ噴锛氬鏉傜粨鏋勪慨姝ｄ笉鍐嶅彧鏄嚑浣曡鍒欙紝鑰屽彲浠ョ粰鍑鸿涔夊師鍥狅紝渚嬪 header_role_support銆乵ostly_data_like銆乵ostly_unit銆?
浠庣郴缁熻璁¤搴︾湅锛孉 鏄涔夌悊瑙ｅ眰锛孋 鏄涔夌害鏉熶笅鐨勫鏉傜粨鏋勪慨姝ｅ眰銆備簩鑰呭叡鍚屼娇琛ㄦ牸缁撴瀯璇嗗埆缁撴灉鏇存帴杩戦噾铻嶆枃妗ｅ悗缁垎鏋愭墍闇€瑕佺殑缁撴瀯鍖栬〃绀恒€?
## 5. 鍙鐜板疄楠岃矾寰?
鏉垮潡 A 鐩稿叧缁撴灉涓昏淇濆瓨鍦細

```text
C:\Users\realxusun\Desktop\table_transformer\tatr_abc\experiments\module_a
```

鍏朵腑锛?
```text
role_ablation_summary.csv
tatr_with_roles.json
tatr_cells_with_roles.csv
runs/<timestamp>_<feature_set>/
```

鏉垮潡 C 鐩稿叧缁撴灉涓昏淇濆瓨鍦細

```text
C:\Users\realxusun\Desktop\table_transformer\tatr_abc\experiments\module_c
C:\Users\realxusun\Desktop\table_transformer\tatr_abc\experiments\abc
```

鍏朵腑锛?
```text
abc_header_spanning_metrics.csv
raw_b_header_spanning_metrics.csv
baseline_plus_A_B_C_predictions.json
raw_b_header_spanning_baseline.json
```

杩欎簺鏂囦欢鍏卞悓璁板綍浜嗕粠 cell 缁撴瀯棰勬祴銆佽涔夎鑹查娴嬶紝鍒板鏉?header/spanning 淇鐨勫畬鏁村疄鐜伴摼璺€?
