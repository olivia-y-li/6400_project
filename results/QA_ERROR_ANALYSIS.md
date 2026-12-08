# End-to-end QA accuracy and provenance

The evaluation uses the five saved **k=5** runs on the HotpotQA and QASPER eval splits. Each system answered 500 questions per benchmark, for 5,000 answer records. Answer exact match (EM) and token F1 were recomputed against the processed references. QASPER uses the best score across retained annotator answers. Its EM is a project metric. [Recorded results and confidence intervals](SUMMARY.md)

## Answer accuracy

| System | HotpotQA answer EM | HotpotQA token F1 | QASPER answer EM | QASPER token F1 |
|---|---:|---:|---:|---:|
| BM25 | 42.8% | 56.1% | 11.0% | 23.7% |
| Dense | 41.6% | 55.4% | 11.0% | 22.0% |
| Hybrid | 43.4% | 58.4% | 12.6% | 26.5% |
| Hybrid + rerank | 48.4% | 64.4% | 12.8% | 27.1% |
| Hybrid + rerank + decomposition | 49.2% | 65.7% | 13.2% | 27.4% |

## Retrieval quality

Complete Recall@5 measures whether the retrieved chunks cover every evidence unit in at least one annotated gold set under the project's 50% unit-coverage rule. Recall@5 gives partial credit for coverage. MRR@5 measures the rank of the first chunk labeled as gold.

| System | HotpotQA Recall@5 | Complete Recall@5 | MRR@5 | QASPER Recall@5 | Complete Recall@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 66.8% | 41.6% | 0.772 | 17.9% | 16.8% | 0.105 |
| Dense | 72.0% | 48.8% | 0.855 | 15.0% | 13.4% | 0.097 |
| Hybrid | 74.0% | 50.6% | 0.848 | 21.7% | 20.4% | 0.137 |
| Hybrid + rerank | 83.1% | 66.2% | 0.954 | 26.8% | 25.0% | 0.173 |
| Hybrid + rerank + decomposition | 83.3% | 66.6% | 0.954 | 26.6% | 24.8% | 0.174 |

![Answer EM, answer token F1, and Complete Recall@5 by system and benchmark](qa_accuracy.png)

## Error patterns

The following counts use the full decomposition system. A partial retrieval covers some gold units but no complete set. A miss covers zero gold units under the project's rule. An EM error may still receive token overlap credit.

| Benchmark | Evidence retrieved | Questions | Exact matches | EM errors | Token F1 = 0 |
|---|---|---:|---:|---:|---:|
| HotpotQA | Complete | 333 | 204 | 129 | 33 |
| HotpotQA | Partial | 163 | 42 | 121 | 80 |
| HotpotQA | Miss | 4 | 0 | 4 | 3 |
| QASPER | Complete | 124 | 29 | 95 | 11 |
| QASPER | Partial | 20 | 3 | 17 | 5 |
| QASPER | Miss | 356 | 34 | 322 | 146 |

- **HotpotQA:** Exact match reached 61.3% when a full gold set was retrieved. The 129 EM errors in that group include 33 zero-F1 answers. Evidence coverage can coexist with answer extraction errors and wording differences.
- **QASPER:** The full system missed all annotated evidence on 356 questions, and all cited chunks came from other papers on 318 questions. The pooled corpus makes paper-relative wording such as “their model” ambiguous. The 34 exact matches in the retrieval-miss group show that string agreement can occur without overlap with the annotated evidence.
- **Decomposition:** It changed the top-five chunk set on 66 HotpotQA and 70 QASPER questions. Against hybrid + rerank, it improved answer F1 on 12 HotpotQA questions and reduced it on 5. On QASPER it improved 15 and reduced 18. These are per-question win counts. [Paired score differences](SUMMARY.md)
- **BM25 versus dense:** On HotpotQA, dense alone completed the gold evidence set on 105 questions where BM25 did not, and BM25 alone did so on 69. On QASPER, the counts were 25 for dense and 42 for BM25. HotpotQA answer F1 still favored BM25 on 83 questions and dense on 76.

## Citation audit

A valid model citation is a chunk ID from that answer's retrieved top five. Each resolved citation was joined to its source document, section, and exact chunk text, and the text was checked against its recorded source offsets. The gold columns apply the same unit-coverage rule to **cited chunks only**. Gold overlap measures agreement with the annotated evidence. Whether the text supports the answer's specific claim is reviewed in the examples below.

| Benchmark | System | Answers with valid model citation | Cite ≥1 gold unit | Cite a complete gold set |
|---|---|---:|---:|---:|
| HotpotQA | BM25 | 500/500 | 438/500 | 155/500 |
| HotpotQA | Dense | 500/500 | 463/500 | 179/500 |
| HotpotQA | Hybrid | 500/500 | 465/500 | 190/500 |
| HotpotQA | Hybrid + rerank | 499/500 | 484/500 | 253/500 |
| HotpotQA | Hybrid + rerank + decomposition | 499/500 | 483/500 | 257/500 |
| QASPER | BM25 | 500/500 | 76/500 | 68/500 |
| QASPER | Dense | 500/500 | 68/500 | 53/500 |
| QASPER | Hybrid | 500/500 | 98/500 | 83/500 |
| QASPER | Hybrid + rerank | 500/500 | 101/500 | 88/500 |
| QASPER | Hybrid + rerank + decomposition | 500/500 | 101/500 | 89/500 |

**Citation exception.** The sole affected question asked which sport Virginia Ruzici and Andy Murray play (`5add97c15542997545bbbd80`). Both rerank variants answered “tennis” and emitted the same misspelled ID, `hp::Virginia Ruzicki::sec0::c0`. The reviewed correction points to the retrieved `hp::Virginia Ruzici::sec0::c0` in **Virginia Ruzici**, which says she “is a former professional tennis player from Romania.” Murray's source was outside both retrieved sets, so the recovered citation supports only one half of the comparison. The reference “professional tennis player” gives the recorded answer EM 0 and F1 0.50. The two corrections are stored as reviewer annotations in the local provenance JSONL exports. The table uses the raw model output.

The per-answer evidence exports are saved locally in `data/results/qa_analysis/` as `hotpotqa_provenance.jsonl` and `qasper_provenance.jsonl`. Each record retains the generated answer, references, five retrieved IDs, original citation evidence, and any reviewed correction.

## Representative examples

### HotpotQA · Decomposition found the bridge and both sources

**Question** · What is the 2010 population of the city 2.1 miles southwest of Marietta Air Force Station?  
**Reference** · 51,271.  
**Hybrid + rerank** · 49,734 (EM 0, F1 0). The cited **Minnetonka, Minnesota** chunk `hp::Minnetonka, Minnesota::sec0::c0` says, “The population was 49,734 at the 2010 census.” It gives the right type of fact for the wrong city.  
**With decomposition** · 51,271 (EM 1, F1 1). The first step resolved the city to Smyrna, and the top five then covered both gold facts.

- **Marietta Air Force Station** · `hp::Marietta Air Force Station::sec0::c0` · “It is located 2.1 mi northeast of Smyrna, Georgia.”
- **Smyrna, Georgia** · `hp::Smyrna, Georgia::sec0::c0` · “As of the 2010 census, the city had a population of 51,271.”

Question ID `5a8d7b1755429941ae14dfc6`.

### QASPER · An incorrect bridge redirected retrieval

**Question** · How is their NER model trained?  
**References** · “Using SpaCy” and “Trained using SpaCy and fine-tuned with their data of hotel and location entities.”  
**Hybrid + rerank** · “The model is initialized with SpaCy's English NER model, then fine-tuned using their data, consisting of 21K messages labelled with hotel and location entities.” The cited **Real-World Conversational AI for Hotel Bookings** chunk `qa::1908.10001::sec8::c0` says, “We use SpaCy to train custom NER models.” The longer answer scores EM 0 and F1 0.56.  
**With decomposition** · “The models are trained through fine-tuning by adding a fully connection layer and a CRF layer after the output of pre-training models, using cross entropy loss for the task.” The bridge answer was “TENER,” which redirected the follow-up to “How is TENER trained?” The run went from complete gold coverage to zero and cited papers about other models (EM 0, F1 0.22).

- **Application of Pre-training Models in Named Entity Recognition** · `qa::2002.08902::sec12::c0` · “During fine-tuning, we add a fully connection layer and a CRF layer after the output of pre-training models.”
- **How multilingual is Multilingual BERT?** · `qa::1906.01502::sec2::c0` · “The whole model is then fine-tuned to minimize the cross entropy loss for the task.”

Question ID `25a8d432bf94af1662837877bc6c284e2fc3fbe2`.

### QASPER · The citation supported a different paper's answer

**Question** · Which is the baseline method?  
**Reference** · “non-pretrained Transformer baseline,” from **Fine-tune BERT for Extractive Summarization**.  
**Full system** · “a standard model without any length correction” (EM 0, F1 0).  
**Cited evidence** · **Correcting Length Bias in Neural Machine Translation** · `qa::1808.10006::sec10::c0` · “The baseline method is a standard model without any length correction.”  
**Gold evidence missing from retrieval** · **Fine-tune BERT for Extractive Summarization** · `qa::1903.10318::sec8::c0` · “For comparison, we implement a non-pretrained Transformer baseline which uses the same architecture as BERT, but with smaller parameters.”

Question ID `00df1ff914956d4d23299d02fd44e4c985bb61fa`.

### QASPER · The answer omitted a retrieved fact

**Question** · What was the architecture of the 2017 Challenge Winner model?  
**References** · “Region-based CNN” and “R-CNN architecture.”  
**Full system** · “Teney et al. introduced the use of object detection on VQA models. The model helps in narrowing down the features and apply better attention to images.” (EM 0, F1 0.)  
**Cited evidence** · **Visual Question Answering using Deep Learning: A Survey and Performance Analysis** · `qa::1909.01860::sec3::c0` · “Teney et al. introduced the use of object detection on VQA models and won the VQA Challenge 2017.”  
**Retrieved evidence omitted from the citations** · Same paper, `qa::1909.01860::sec3::c1` · “The model employs the use of R-CNN architecture and showed significant performance in accuracy over other architectures.” The first five chunks covered a complete annotated set, but the output described the technique without naming the architecture.

Question ID `00aea97f69290b496ed11eb45a201ad28d741460`.
