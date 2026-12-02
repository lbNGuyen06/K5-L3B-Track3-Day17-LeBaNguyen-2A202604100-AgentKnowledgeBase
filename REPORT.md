# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** LeBaNguyen · **MSSV:** 2A202604100 · **Provider / model:** `LLM_PROVIDER=claude-cli`, `MODEL_STRONG=sonnet`, `MODEL_FAST=haiku`

## 0. Đọc repo

1. **Công bằng giữa các hệ thống.** Mọi hệ thống dùng chung câu hỏi, cùng hàm sinh câu trả lời `generate` (strong model) và cùng judge; `benchmark.run_one` gọi `llm.reset_usage()` trước mỗi câu để đo riêng token, độ trễ và chi phí của từng (hệ thống, câu), và loại chi phí judge ra. Bộ đếm là `threading.local`; khi một hệ thống chạy song song bằng `llm.imap/pmap`, usage của các thread con được `_merge` vào bộ đếm của thread gọi (`kb/llm.py`), nên không bị mất token.
2. **Metadata của trang** (`data/raw/*.md`): `url, title, section, prev, next, links, symbols`. `section` dùng cho cạnh `IN_SECTION` và để dedup chỉ so trang khác section; `prev/next` tạo cạnh `NEXT` và là nguồn của tool `follow_links`; `links` tạo cạnh `LINKS_TO` và cũng cho `follow_links`; `symbols` tạo node `sym:` và cạnh `MENTIONS`, rồi được `seeds()` của GraphRAG khớp với câu hỏi.
3. **Loại câu hỏi** (25 câu): single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Ở mục 7, flat thua rõ nhất ở loại `conflict` (q11).

## 1. Khám phá corpus

110 trang, trung bình 4.032 ký tự/trang.

| Section | Số trang | | Section | Số trang |
|---|---|---|---|---|
| timeline-js | 24 | | integrations | 6 |
| timeline-react | 21 | | about | 5 |
| examples | 13 | | graph-nexus | 3 |
| features | 12 | | site | 1 |
| installing | 10 | | basics | 8 |
| best-practices | 7 | | | |

Trang dài nhất: `graph-nexus-timeline-js-api` (41.246 ký tự); ngắn nhất: `examples-teammessages` (105). Số cặp gần trùng (Jaccard shingle 5 từ ≥ 0,5, khác section): **16 trang bản sao** theo `find_near_duplicates` (script riêng của tôi đếm 17 cặp vì tokenizer khác), toàn bộ là cặp `timeline-js` ↔ `timeline-react` (cao nhất: `handling-time` 0,98, `time-zones` 0,97). Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8); 76/110 trang không có symbol nào.

**Nhận xét.** 45 trang `timeline-*` gồm các cặp gần như giống hệt, nên một top-k theo chunk dễ bị hai bản của cùng một nội dung chiếm chỗ. Độ dài trang chênh nhau 400 lần (105 → 41.246 ký tự) nên chunk cố định cắt trang API dài mà mất ngữ cảnh heading. Symbol như `Chart.load` rải ở 12 trang, nên một câu hỏi về nó phải gom nhiều trang; và cùng một sự kiện có thể bị mô tả mâu thuẫn giữa các trang (PDF ở mục 4).

## 2. Chunking, BM25, flat RAG

`fixed`: 499 chunk, trung vị 1.200 ký tự; `heading`: 810 chunk, trung vị 386 ký tự. Page recall@6 (BM25, 23 câu có gold): `fixed` 30/34 = 88%, `heading` 31/34 = 91%.

| Câu | Gold page | `fixed` top-6 (hạng) | `heading` top-6 (hạng) |
|---|---|---|---|
| q06 | self-links, graph-centrality | 2/2 (3, 2) | 2/2 (3, 1) |
| q10 | 3d-view, map-mode | 1/2 (3) | 1/2 (1) |
| q11 | pdf-export, about-security, third-party-libraries | 2/3 (2, 3) | 3/3 (6, 2, 1) |
| q13 | timeline-js-migration | 1/1 (2) | 1/1 (1) |
| q17 | aggregate-links, alpha-beta-features | 2/2 (4, 1) | 2/2 (2, 1) |

Lợi thế của `heading` nhỏ (+1 trang trên 34, rõ nhất ở q11) và không thắng mọi câu (q04, q07, q18 hạng xấu hơn một chút). Breadcrumb `Title > H2 > H3` đưa từ khoá của heading vào văn bản được chấm điểm BM25, nên một đoạn ngắn về `setMapMode` vẫn mang chữ "map mode" của tiêu đề trang. Tokenizer tách `camelCase` và `dotted.names` (`GraphNexus.webGLSupport()` → `graphnexus`, `web`, `gl`, `support`…) để câu hỏi viết "WebGL support" khớp với tên API viết liền.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (single_hop) | 1 | `answer` | judge: đủ bằng chứng |
| q06 (multi_hop) | 1 | `answer` | judge: đủ bằng chứng (cả hai gold page đã có) |
| q24 (unanswerable) | 3 | `search` ×3 | bước 3 không thêm bằng chứng mới (kẹt) → "The documentation does not cover this." |

Tôi đã thử q06, q09, q10, q18 để tìm một câu phải dùng `follow_links`: **không câu nào kích hoạt `follow_links` hay `open_page`**; cả bốn dừng ở bước 1 với `sufficient=True`. Với q09, q10, q18, bằng chứng ban đầu chỉ có 1/2 gold page nhưng judge vẫn cho là đủ, tức là fast model có xu hướng đánh giá bằng chứng là đủ quá sớm; q18 là câu mất điểm (0,5) ở flat và agentic, nên trường hợp này có hậu quả thật. Tôi không ghép trace của một câu khác để lấp chỗ này.

Chi phí so với flat (trung bình 25 câu): agentic dùng 2,4 lời gọi/câu (flat: 1,0), 2.702 token vào (flat: 1.117), độ trễ 9,6 s (flat: 4,1 s); phần tăng thêm chủ yếu là lời gọi judge bằng fast model, nên cost/q gần như bằng flat (0,0035 USD).

## 4. Compiled wiki

- Các dòng `CONFLICT:` về PDF trong `data/wiki/export.md` (nguyên văn):
  - `CONFLICT: PDF export needs no dependency to install, import or load because the PDF writer is built in [graph-nexus-features-pdf-export] vs PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security]`
  - `CONFLICT: PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries] vs the PDF writer is built into Nexus with no dependency [graph-nexus-features-pdf-export]`
  - `CONFLICT: PDF export requires pdfkit.standalone.cjs and svg-to-pdfkit.cjs when upgrading a UMD installation [graph-nexus-installing-upgrading] vs PDF export needs no dependency to install, import or load [graph-nexus-features-pdf-export]`
- **Kiểm tra trên trang gốc:** `graph-nexus-features-pdf-export` (dòng 20): "None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag." Còn `about-security` (dòng 27) nói PDF export "requires importing PDFKit...", `installing-upgrading` (dòng 74) ghi `pdfkit.standalone.js ... Required for PDF export`, `third-party-libraries` (dòng 25) ghi "PDF export uses PDFKit". Tức là 1 trang nói không cần, 3 trang nói cần: mâu thuẫn là thật.
- Lọc near-duplicate: 16 trang bản sao. Thống kê `conflict_lines: 49` là số đếm thô: bộ lint đếm mọi dòng gạch đầu dòng có chữ "conflict" (kể cả "None found..."), trong khi chỉ 45 dòng bắt đầu bằng `CONFLICT:` ở các bài wiki; và có dòng không thật sự mâu thuẫn (vd. `frameworks.md`: "no runtime dependencies" vs "map mode và PDF export cần dependency", thực ra bổ sung nhau).
- Chi phí index wiki (`out/index_costs.json`): 122 lời gọi, 215.610 token vào / 76.496 token ra, 883,8 s LLM, 0,6174 USD (giá niêm yết; token là ước lượng vì dùng `claude-cli`).

## 5. Knowledge graph

1.161 node, 4.290 cạnh. Theo lớp: deterministic 1.242, llm 991, derived 2.057.

| Loại node | Số lượng | | Quan hệ | Số lượng | Lớp |
|---|---|---|---|---|---|
| Symbol | 266 | | MENTIONS | 434 | deterministic |
| Feature | 213 | | LINKS_TO | 347 | deterministic |
| Option | 156 | | MEMBER_OF | 256 | deterministic |
| Value | 128 | | IN_SECTION / NEXT | 110 / 95 | deterministic |
| Page | 110 | | CONFIGURED_BY / REQUIRES | 276 / 244 | llm |
| Method | 73 | | PART_OF / DEFAULT_IS | 179 / 102 | llm |
| Component | 66 | | ALTERNATIVE_TO / IGNORES | 73 / 49 | llm |
| Library / Mode | 53 / 40 | | INCOMPATIBLE_WITH / REPLACED_BY | 43 / 25 | llm |
| Event / Section / Object | 34 / 11 / 11 | | MENTIONED_IN / RELATED | 1.331 / 726 | derived |

- **Tỉ lệ triple bị loại:** *không đo được.* `extract_triples` chỉ trả về triple hợp lệ và không đếm số bị loại, nên tôi chỉ có số triple được giữ (991) chứ không có tỉ lệ sai ontology / sai evidence. Đây là một giới hạn của lần chạy này.
- **3 triple hữu ích nhất:** (1) `PDF export -[DEFAULT_IS]-> no extra dependencies` [pdf-export] cùng `PDF chart export -[REQUIRES]-> PDFKit` [about-security]: đặt hai phía của mâu thuẫn PDF cạnh nhau trên cùng node; (2) `bind() -[REPLACED_BY]-> on()` [basics-events-basics], trả lời nhanh câu "API nào thay thế"; (3) `extents -[INCOMPATIBLE_WITH]-> map mode` [basics-map-mode] (tương tự `fitTo`), hữu ích cho câu cross_component.
- **1 triple sai lọt qua bộ lọc:** `Beta features -[REQUIRES]-> Breaking Changes` [about-alpha-beta-features]. Evidence là câu có thật ("we reserve the right to introduce breaking changes to the API...") nên qua `evidence_ok`, nhưng câu đó không nói Beta *cần* Breaking Changes. Bộ lọc chỉ kiểm tra trích dẫn có xuất hiện trong trang, không kiểm tra trích dẫn có *ủng hộ* quan hệ. Tương tự `off -[REQUIRES]-> on` [events-basics] và các Option tên một ký tự (`w`, `h`, `t`).

## 6. GraphRAG

- **q11:** hub cut-off 40: subgraph 168 node/366 cạnh; context gồm 6 trang (`pdf-export`, `chart-export`, `installing-...-rollup`, `graph-nexus`, `about-security`, `installing-upgrading`), chứa **2/3 gold page** (thiếu `third-party-libraries`, nhưng câu trả lời vẫn trích được nó qua các fact). Flat top-6 chứa 3/3. Trước khi có lớp LLM, con số này chỉ là 1/3. Cả `graph` và `hybrid` đều nêu rõ mâu thuẫn (điểm 1,0), trong khi flat chọn một phía và nói các nguồn "đồng ý" (điểm 0,5).
- **Bỏ hub cut-off** (chỉ đo phần truy hồi): subgraph phình lên 451 node/1.175 cạnh (×2,7 / ×3,2) nhưng context cuối cùng giống hệt (cùng 6 trang, cùng 2/3 gold). Tôi không sinh câu trả lời cho trường hợp này, nên chưa có dẫn chứng về chất lượng câu trả lời.

## 7. Benchmark

25 câu · generator = judge = `sonnet`.

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 12% | 0% | 6.90 | 1.0 | 47 / 202 | 0.0021 | 0 |
| flat | 94% | 93% | 4.19 | 1.0 | 1117 / 123 | 0.0035 | 0 |
| agentic | 96% | 92% | 9.61 | 2.4 | 2702 / 187 | 0.0035 | 0 |
| wiki | 86% | 91% | 4.16 | 1.0 | 2329 / 128 | 0.0059 | 0 |
| graph | 88% | 75% | 3.98 | 1.0 | 2655 / 124 | 0.0066 | 0 |
| hybrid | 92% | 96% | 4.14 | 1.0 | 2839 / 139 | 0.0071 | 0 |

Accuracy theo loại: conflict (n=1): flat 50%, agentic 50%, wiki/graph/hybrid 100%. multi_hop (n=4): wiki 100%, flat/agentic/graph 88%, hybrid 75%. cross_component (n=3): flat/agentic/hybrid 100%, wiki/graph 67%. aggregation (n=2): agentic 100%, wiki 50%, còn lại 75%. single_hop (n=13): flat/agentic 100%, wiki 88%, graph 92%, hybrid 96%.

1. **Hệ thống thắng theo loại.** `conflict`: wiki/graph/hybrid thắng ở q11 vì chúng đưa cả hai phía của mâu thuẫn vào context hoặc đã gom sẵn dòng `CONFLICT:`, còn flat nêu chỉ phía "cần PDFKit". `single_hop`/`cross_component`: flat và agentic đủ tốt, wiki và graph thua ở q09 (wiki: "documentation does not cover this" dù recall 1,0) và q14 (graph: recall 0, cũng từ chối trả lời). `multi_hop`: wiki thắng q18 (1,0 so với flat 0,5, flat thiếu ý "major version ra khoảng mỗi năm"). Mỗi loại chỉ có 1–4 câu nên đây là quan sát, không phải kết luận.
2. **Recall có giải thích accuracy không?** Một phần: graph có recall thấp nhất (75%) và accuracy thấp thứ hai (88%). Nhưng recall cao vẫn sai: flat q11 (recall 1,0, điểm 0,5: có đủ 3 trang nhưng không nêu mâu thuẫn), flat q07 (recall 1,0, điểm 0,5: bỏ sót ý betweenness), wiki q09 (recall 1,0, điểm 0). Ngược lại, graph q11 recall 0,67 mà điểm 1,0. Recall đo trang đã đưa vào context, không đo việc mô hình có dùng đúng thông tin hay không.
3. **Điểm hoà vốn.** Chi phí index một lần: wiki 0,6174 USD, graph 0,7622 USD. Tiết kiệm lúc hỏi so với flat = cost/q flat − cost/q hệ thống: wiki 0,0035 − 0,0059 = **−0,0025**, graph 0,0035 − 0,0066 = **−0,0031**, hybrid −0,0036. Hiệu âm nên wiki/graph **không bao giờ hoà vốn** về token trên corpus này: mỗi câu chúng dùng nhiều token đầu vào hơn flat (2.329 / 2.655 so với 1.117) và accuracy không cao hơn. Giá trị của chúng là phát hiện mâu thuẫn, không phải tiết kiệm.
4. **Kiểm tay 5 câu của judge:** đã đối chiếu `expected` với câu trả lời và lý do của judge cho: flat q11 (0,5), flat q18 (0,5), flat q07 (0,5), wiki q09 (0,0), graph q14 (0,0). Tôi đồng ý với judge **5/5** (q09 là ca biên: câu trả lời có nêu "combos cannot be opened in map mode" nhưng thiếu hai ý chính, 0 hoặc 0,5 đều có thể bảo vệ được). Thiên lệch có thể có khi judge cùng model với generator: ưu ái câu trả lời giống văn phong của chính nó (self-preference), ưu ái câu dài; và judge là model mạnh nên có thể rộng tay với câu có vẻ hợp lý.

**Ý nghĩa thống kê (bootstrap có cặp, 1.000 lần, so với flat).** Cả 25 câu: agentic +2,0 điểm [0,0; +6,0], wiki −8,0 [−22,0; +6,0], graph −6,0 [−18,0; +4,0], hybrid −2,0 [−8,0; +4,0]; chỉ closed_book khác biệt rõ (−82,0 [−92,0; −70,0]). Nhóm multi_hop + cross_component + conflict (n=8): wiki 0,0 [−31,2; +25,0], graph −6,2 [−37,5; +18,8], hybrid 0,0 [−18,8; +18,8]. Không hệ thống nào hơn flat ≥ 15 điểm trên nhóm này, nên bonus "graph thắng có lý do" không đạt.

**Giới hạn.** Chỉ 25 câu, một lần chạy; loại `conflict` có 1 câu. Dùng `claude-cli` nên token là ước lượng và giá là giá niêm yết, không phải tiền thực trả; judge cùng model với generator. Dữ liệu `bench_results.jsonl` có dòng lặp do hai lần chạy chồng nhau (bảng dùng "lần sau thắng"; câu trả lời giống nhau vì có cache), nên độ trễ có thể là số phát lại từ cache.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn flat RAG (heading chunks + BM25) làm mặc định, thêm agentic nếu chấp nhận độ trễ gấp đôi, và dùng wiki biên dịch như một công cụ kiểm tra tài liệu offline, vì ..."*

Flat đạt 94% với 1,0 lời gọi/câu và 0,0035 USD/câu; agentic chỉ hơn +2 điểm (khoảng tin cậy chạm 0) mà tốn 2,4 lời gọi và gấp đôi độ trễ; wiki và graph đắt hơn mỗi câu, tốn thêm 0,62–0,76 USD index và không hoà vốn, nhưng wiki đã tự tìm ra mâu thuẫn PDF mà flat bỏ sót ở q11. Vì vậy, nếu chất lượng tài liệu quan trọng, chạy bước biên dịch wiki một lần để lint mâu thuẫn giữa các trang rồi sửa tài liệu có lẽ đáng giá hơn dùng nó làm đường trả lời mặc định. Kết luận này dựa trên 25 câu và một lần chạy, cần thêm dữ liệu trước khi áp dụng thật.
