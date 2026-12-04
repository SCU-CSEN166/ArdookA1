
# CSEN 166 — Term Team Project for Social Impact (TTP4SI)

**Team:** A1

**Challenge:** Ardook

**Members:** Emily Ramos, Flora Li, Avner Chen

**Link:** https://github.com/SCU-CSEN166/ArdookA1

**Last updated:** 12/3/2026

> **How to use this README:** Maintain this single file throughout the project. Complete the Week 5 project plan first, then update the appropriate weekly section before each milestone. Be specific and honest: describe what you attempted, what worked, what did not work, and what evidence supports your conclusions. For every week, document each member's actual contribution. If a task was not completed, explain the blocker and next step. Do not include private or sensitive data in this public README.

## Remember - Best Practices

### Data access and privacy
[Explain where authorized data can be accessed. Do not commit personal information, private WhatsApp exports, API keys, credentials, or restricted grant/application records. Use synthetic or anonymized examples in the README.]

### Known limitations
The model needs to be tested with more real grant data in the future rather than simply eynethic data/teacher-provided data. The model is also very conservative about whether it predicts a grant to be suitable or not for Ardook, since it focuses on reducing false positives. 

## Week 5 — Scope: Project Plan

**Deliverable during Week 6 Lab:** A project plan (write in this README file) describing your problem formulation, proposed approach, each team member's responsibilities, proposed baseline models with Hugging Face links, proposed evaluation metrics, proposed data with links, and goals for each week.

### 1. Problem formulation and social impact
- **Problem:** Ardook is an Armenian-based organization. Nonprofits such as Ardook apply for various types of grants, and our problem is to determine which ones are well-fit for Ardook.
- **Intended users:** Intended users are the members of the Ardook organization who are going to apply for grants. 
- **Inputs and outputs:** The system will recieve a grant that Ardook can apply to and will output a recommendation score indicating how well-fit it is for the organization, as well as recommended actions.
- **Success criteria:** Our success criteria would be solid reasoning behind whether the provided grant is a good fit, able to be nuanced in judgement, and provides actionable steps for organizers. 
- **Constraints and risks:** Hallucination of recommendations (providing invalid/inaccurate info). There may not be enough data currently to parse through.

### 2. Proposed technical approach
- **Pipeline:** Our pipeline consists of inputting data and then immediately doing text preprocessing. After doing the text preprocessing, we will be doing some feature extraction where we use like TF-IDF and keyword matching. After doing the feature extraction, we will do a model comparison, which can help us decide on the ranking and evaluation of those models that we would be able to use to get a final output.
- **Baseline(s):** We can train a logistic regression model to be able to handle our grants and identify certain keywords that might be helpful for determining grant eligibility. We use TF-IDF to identify keywords in the descriptions of the grants in the database. Then we could calculate the similarity score using cosine similarity. Then, for the logistic regression model, we would classify the grants into different categories, such as women-focused, disability focused, children/family-focused, or general funding. We will then compare the predictions against the semantic similarity models. 
- **Proposed models/tools:** [Name, purpose, and link to each Hugging Face model or other resource.]
  - [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) - [It creates sentence embeddings for semantic search and similarity, which we will look at keywords like Women, Female, Small Business]
  - [bge-m3](https://huggingface.co/BAAI/bge-m3) - [Highly capable of cross-lingual alignment, so it is good for Armenian, Georgian, or other foreign languages that aren't English]
  - [Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression) - [It is the primary supervised baseline that we will use, where it can sort and classify grants into categories, which is especially useful in TF-IDF score calculation]
  - [BART-Large-MNLI](https://huggingface.co/facebook/bart-large-mnli) - [It is a zero-shot classifier that classifies grants into predefined categories without a huge labeled dataset. It is useful for limited data of examples of each grant category.]
  - [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) - [This is a smaller transformer model that can be fine tuned to our grant dataset, as it is useful in the comparison of classification performance and logistic regression.]
- **Alternative approach:** [If the baseline underperforms, we will use a hybrid search where we can combine keyword matching with semantic similarity, which can be helpful in keyword matching and concepts that may have different wording. If we then collected more labeled grant examples, we can then fine-tune the models such as DistilBERT to categorize grants more accurately. Then we will look at ranking the grants to see which ones have a stronger relationship. Then if we have time, we look at extraction of other data such as demographics, ownership, organization type and/or their funding purposes.]

### 3. Proposed data
| Dataset/source | Link or access instructions | Purpose | Size / languages | Privacy or usage considerations |
|---|---|---|---|---|
| Synthetic Data  | [URL](https://docs.google.com/spreadsheets/d/1vEmw_SD_ZDxQbQ-pE6rCKqWJaf-RASZWW6QTLTP5HtI/edit?gid=823558156#gid=823558156) | Training/Evaluation | Synthetic Data Created to Train/Test the Model dataset of 70 so far | --- |
| synthetic data (2) | training/evaluation of new baseline |---|---|---|
|Ardook All Grant Recommendations | [URL](https://drive.google.com/file/d/10EcaXrXUItPKAJwdqx6BTepwhGWMQIUn/view) | |---|

- **Data preparation:** Removing duplicate rows, making sure numerical features are on a scale that[Cleaning, anonymization, annotation, splitting, deduplication, etc.]
- **Data limitations:** Our provided dataset is currently small, so we need more data to train our model on.

### 4. Proposed evaluation
| Metric | What it measures | How it will be calculated | Target / success criterion |
|---|---|---|---|
| Accuracy | accuracy | number of correct predictions/number of total predictions | aim for 1.0 |
| Precision | precision | number of recommended grants are revelant | Aim to be above 0.7| 
| Recall | recall | number of relevant grants the model sucessfully identified | Aim to be above 0.7| 


| Advanced Metrics | What it measures | How it will be calculated | Target / success criterion |
|---|---|---|---| 
| Hard Constraints | Ability to identify and reject ineligible grants | number of correct predictions/number of total predictions | aim for 1.0 |
| Evidence Grounding | Hallucination avoidance | recommended criteria backed by verbatim text spans/total eligibility criteria claims generated | aim for 100% |
| False positive | Rate at which inadmissible grants are recommended | ineligible grants/total grants | aim for 0 |

- **Evaluation examples:** We will look at the direct wording of Women, Female, and Small Business in particular, and from there we will look at related examples of like Female/Women-Owned Enterprises or Entrepreneurship as well as Business Ownership. Further along, we will look at Disability inclusion, underserved communities, and family-oriented. 
- **Human verification:** At least two team members will check for baseline eligibility throughout all the grants, whether it is US-based or elsewhere.  
- **Failure cases to watch:** Two cases that we will watch for are early misclassification that are way larger than we expected, or any wrong classification that we need to either relabel the data or input more data to train. 

### 5. Team responsibilities
| Member | Primary responsibility (Data / models / evaluation / integration / etc.) | Specific Weekly contribution (work completed) | Planned next task |
|---|---|---|---|
|Emily | Data collection and model testing|Repository setup and preliminary plan| Find suitable data to supplement the current data|
|Flora|Data and models|Creating Fake/Synthetic Data plan, and wrote the Evaluation examples, Human Verification, and failure cases to watch. I also found the models that we will use in training of our datasets. Introduced more metrics that we could use to evaluate our models. |Find real data that aren't aligned with Ardook just to test the model more to make sure it is accurate or precise|
| Avner | Models and evaluation metrics | Helped define evaluation metrics and model/evaluation criteria in our initial plan | Research additional candidate models and test pipeline behavior as data and baselines take shape |
---

## Week 6 — Build: Working Baseline

**Deliverable during Week 7 Lab:** A runnable baseline, setup/run instructions, and 1–2 example inputs and outputs. Update this section with what worked, what failed, and individual contributions.

### Implementation status
- **What runs end-to-end now?** We built a pipeline that compares descriptions of each grant against Ardook's profile to figure out grant/fuding opportunities. We loaded the grant data from Excel Spreadsheets with Pandas, which helped us preprocess and clean our data that focuses on descriptions and eligibility. After that, we let it score and rank each grant in the category. So far, we worked at a basic level using TF-IDF and MiniLM-L6-V2. 
- **How to run it:** Python in Jupyter Notebook utilizing WAVE
- **Model(s) and data actually used:** TF-IDF (Scikit-learn): NLP baseline to compare grant descriptions based on keyword and text similarity. all-MiniLM-L6-V2 to explore semantic similarity between profile/grant descriptions, which goes beyond the normal keyword lookup. I have attempted to use BGE-M3 as a multilingual embedding model, but encountered difficulties with execution.  
- **Example 1:** Input: "We are a women-led NGO in Armenia focused on gender equality and women's rights."  → Output: From the multilingual spreadsheet that I have used, it outputted: The Women's Foundation in Armenia as the best pick. 
- **Example 2:** Input: Grants supporting women entrepreneurs and business development → Output: From the Ardook data spreadsheet, the rank outputted Program: WomensNet Amber Grant / Startup Grant as the top grant. 
- (see the outputs in the Python file that I have attached to this GitHub; the spreadsheet will be shown in the Lab)

### Attempts and outcomes
| Attempt / change | Worked? (Yes / Partly / No) | Evidence (output, metric, link) | What we learned / next step |
|---|---|---|---|
| Implementation of TF-IDF as a baseline model for comparing Ardook's profile to grants | Worked Yes | (in Python code) | Useful baseline but relies more on shared keywords, which limits looking at contextual relationships. |
| Implementation of all-MiniLM-L6-V2 for semantic similarity | Worked, there is still some error present (amount of observations classified as strong fit/excellent do not match) | (in Python code) | It has semantic embeddings that look at related concepts when exact wording is different. Continue adjusting keywords, search queries, testing and comparing against TF-IDF |
| Attempted to use BGE-M3 using GoogleTranslate Feature | Partly | (in Python code) | I will reduce request frequency and smaller batches |
| Attempted to use BGE-M3 using AutoModelForSeq2SeqLM| Worked Yes | (in Python code) | Look more into other translating features back into English after using models similar to BGE-M3 and testing with other models that also does the same thing as BGE-M3|

### Individual contributions during that week
| Member | What I personally implemented/tested | Result (worked / partly / failed) | Evidence (commit, PR, experiment) | Blocker / next step |
|---|---|---|---|---|
| Flora Li | Model Usage, Model Evaluation, Data Finding/Making, Writing of this ReadMe file, Making of the Python code (using AI)| Worked mostly | https://github.com/SCU-CSEN166/ArdookA1/blob/main/floralifolder/FloraLiOriginalBaseline.ipynb | Work on making a better model by utilizing other metrics and looking into more models that could be used|
| Emily Ramos | Testing of model, README maintenance | Worked, for most part  | [[Link]](https://github.com/SCU-CSEN166/ArdookA1/tree/main/cross_encoder_pipeline) | Work on understanding results and performing comprehensive evaluation of model's performance |
| Avner Chen | README maintenance, nothing implemented this week | Incomplete | N/A | Missed Week 6 lab; catch up with teammates in Week 7 |
---

## Week 7 — Evaluate: Results Checkpoint

**Deliverable during Week 8 Lab:** Preliminary evaluation results, metrics, development-set details, and 2–3 representative successes or failures. Include what you will improve next.


### Evaluation setup
- **Development data:**
Created a dataset of 120 synthetic examples across multiple relevance categories, we needed more "Poor" examples for use. I (Flora) have created synthetic data using AI to generate a set of grants that are related and unrelated to the grants that are more closely aligned with English and Non-English (Armenian, Georgian, etc.) languages. 

- **Metrics and rationale:** [Why these metrics reflect the intended use]
To improve on last week's base line, I (Emily) iterated using Google Gemini to begin to create a pipeline that was intended to measure retrieval ranking quality (Normalized Discounted Cumulative Gain - NDCG), classification performance (Quadratic Weighted Kappa & Macro-F1), disqualifier safety (False Positive Rate on examples with Poor fit), and citation grounding. 

After the lab ended, I was able to get my pipeline to work and I have improved it over the weekend. It sorts grant examples based upon both classification and ordinal metrics.

Accuracy and Balanced accuracy: useful for evaluating the correctness of the model overall. 
Precision: This is one of the most important metrics to improve, as increasing it means we reduce the risk of grants being marked as a good fit when they are not actually well-fit for Ardook, ensuring less wasted effort.

NDCG: NDCG is useful as it allows use to see how relevant results are (beyond just binary categories like relevant/non-relevant). It also rewards relevant results being listed first by applying a logarithmic discount based on the entry's rank (sort of like how a discount is applied to later rewards in MDP using a discount factor.)

Quadratic Weighted Kappa (QWK): For classification, this metric neasures inter-rater or classifier agreement for categorical items (aka agreement between projected values and actual values). It also adjusts for agreements in classification that occurred by chance).       

Macro-F1: With Macro F1, every class is weighted equally, ensuring balance in accuracy across multiple categories while calculating f1 score. 

I (Flora), have used the metrics of Precision, Recall, F1 Score, and Accuracy in my code, and in process of making it more fit, which are not underfit nor overfitting. 

- **Comparison:** [Baseline versus current approach, if different]

Precision: Can measure grants that are actually relevant

Recall: How many relevant grants the model identifies

Accuracy: Percentage of predictions the model gets correct

F1-Score: Balance between recall and precision

| System / version | Metric 1 | Metric 2 | Notes |
|---|---:|---:|---|
| Flora's Baseline (choosing two metrics)| Precision = 0.9375 | Recall = 0.3571 | The Precision is better than the Recall, which means there needs more work on the model on training relevant grants |
| Flora's Current (using testing data) | Precision = 1 | Recall: 0.1818 | The model performs poorly on the relevant data, but precision is good. So more focused on training the recall part. |

### Successes, failures, and interpretation
| Example / category | Expected behavior | Actual behavior | Success or failure? | Likely reason |
|---|---|---|---|---|
| cross-encoder pipeline | input is a pair: query + document. The output is a single numerical score that shows how relevant doc is to query (between 0 to 1) | partial implementation—needs to be completed; Eventually, the pipeline was able to display a variety of important metrics for evaluation. | partial success | Rudimentary implemntation—not polished for reproduction  |
| Precision | Have a strong precision score| The precision has increased from 0.9375 to 1| Success| My model identifies grants that are actually relevant while reducing the number of irrelevant grants.|
| Recall | Have a strong recall score | Recall has decreased from 0.3571 to 0.1818| Failure | Use more training examples and identify more relevant words.|

- **What improved?** I (Flora) have improved the precision.
- **What did not improve?** I (Flora) did not improve the recall, which is in the evidence of my most recent uploaded Python file called FloraLiBaselinePlusEvalMetrics
- **Next experiment:** I (Flora) will adjust scoring weights and use more training examples. 

### Individual contributions during that week
| Member | Work completed | Result (worked / partly / failed) | Evidence | Next step |
|---|---|---|---|---|
| Emily Ramos | Began architecture for cross-encoder pipeline, which takes in synthetic data and is given to another file for evaluation. completing the model for stress-testing on unlabeled dataset. Completed this pipeline over the weekend with updated metrics for testing. | Complete | files will be uploaded—this is the model I am fine tuning: http://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2. | working on fixing minor syntax errors and making sure we are not overfitting. |
| Flora Li | Created a new Baseline with Eval Metrics and created more synthetic data for training and testing purposes| Partly | https://github.com/SCU-CSEN166/ArdookA1/blob/main/floralifolder/FloraLiBaselinePlusEvalMetricsBeforeHiddenTest.ipynb | Changing weights, getting more data, and work on eval metrics that are not nearly as good as I would like it to be. |
| Avner Chen | Reviewed preliminary evaluation metrics and updated evaluation rationales and README documentation | Partly | README.md | Help analyze hidden-test failure cases and prepare edge-case grant tests |
---

## Week 8 — Stress-Test: Reliability on Hidden Data

**Deliverable during Week 9 Lab:** Hidden-test results (as provided by the TA), analysis of at least three important failure cases, and a prioritized improvement plan.

- **Submitted system version / commit:** [Commit hash]
- [Flora's GitHublink: https://github.com/SCU-CSEN166/ArdookA1/blob/main/FloraLiBaselinePlusEvalMetrics%20(3).ipynb]
- **Hidden-test metrics and leaderboard result:** [Results, when available] 
  [Flora's test case link: https://github.com/SCU-CSEN166/ArdookA1/blob/main/floralifolder/Hidden_Test_Results_Flora.txt]
- **Difference from development results:** [Compare; do not assume the hidden set is identical] [One thing that I (Flora) noticed was that for my model, the hidden test has a lower precision, but a higher recall score when the hidden test is compared against the training threshold.]

| Failure case / category | What went wrong | Possible cause | Severity / user impact | Proposed fix |
|---|---|---|---|---|
| Precision | I (Flora) noticed that in the hidden test case, the Precision was 0.75, but in the training/testing that I have done the precision score was 0.9375. | I believe that the possible cause was that I had set a threshold as np.linspace(X_train.min(), X_train.max(), 100) but it is too restrictive, so I decided to use a different approach. | The severity isn't that much, but since most of the data points of the hidden test case had a score of 0.7 or more, but it could be improved. | I changed the threshold to thresholds = np.linspace(0.05, 0.95, 91). |
| Failure in program execution (crossencoder pipeline)  | There was an issue where if multiple GPUs were available, an error was present because the pipeline wasn't sure which one to run on  | Simply did not know the syntax to fix it, and even when I Googled, the issue still arose | Completely prevented pipeline from executing, even though previous steps (such as finetuning the cross encoder) were fine. | Searched after class to find correct terminal commands and added some lines in the code to prevent error |
| Recall | I realized that for the training data, my recall score was 0.3571, which is pretty low. But when tested, it was 0.75.| The possible cause is it has noise where unrelated data might have been leaked into the training data. | The impact is it misses a lot of accurate positive cases, which could be used for Ardook for applying for grants, so I would say pretty severe.  | The fix was I lowered the threshold score from 0.558 to 0.39 in order to catch more accurate positive cases. |

### Changes attempted after stress-testing
| Change | Worked? (Yes / Partly / No) | Evidence | Keep, revise, or revert? |
|---|---|---|---|
| syntax changes in terminal commands | yes | 3834e217e0e0c47b710d2be0e4c3bdf77836849f, 3bf63b0cec96d47ec379af70149b315902460d5c | Keep—was able to get a preliminary combined pipeline working, but accuracy/recall was not ideal. |
| Flora's change of np.linspace(0.05, 0.95, 91)| Partly | The precision remained the same, but the accuracy improved to 0.8, and the ROC-AUC score improved to 0.875.| I would revise a little bit more before Week 10 over the Thanksgiving break.|

### Individual contributions during that week
| Member | Work completed | Result (worked / partly / failed) | Evidence | Next step |
|---|---|---|---|---|
| Flora Li | Redid some of the threshold and coding parts of the model that I have done, and wrote some of the GitHub. | Partly | https://github.com/SCU-CSEN166/ArdookA1/blob/main/floralifolder/FloraLiBaselinePlusEvalMetricsAfterHiddenTestAndFinalForeignLanguagesPipeline.ipynb  https://github.com/SCU-CSEN166/ArdookA1/blob/main/floralifolder/Hidden_Test_Results_FloraWeek9.txt | Work also on the foreign languages part and continue enhancing the model or switching to another stronger model by Week 10. |
| Emily Ramos | Running/updating my cross_encoder pipeline | partial functioning by this week | 3bf63b0cec96d47ec379af70149b315902460d5c | Run combined pipeline on hidden testset to improve model performance. |
| Avner Chen | Ran pipeline with hidden test cases and reviewed findings, README maintenance | Partly | README.md | Expand edge-case and multilingual testing |
---
---

## Week 9 — Responsible AI, Peer Testing, and Final Delivery

**Deliverable during Week 10 Lab:** Document peer-testing feedback, Responsible AI concerns, changes made in response, and the final runnable system. Submit the final project report as instructed.


### Peer testing
- **Team evaluated:** Ardook A4
- **One thing that worked well:** The Installation part, as it was pretty clear
- **One meaningful failure:** We tried to run the system, but we couldn't get it to work, and we asked the group what to do; they pulled out a document of instructions that they had and ran step by step alongside us. 
- **One actionable recommendation:** One recommendation for Ardook A4 is to be clearer and more precise in their instructions on where their results are located, as it was kinda hard to find.  
- **Feedback received from another team:** More precise documentation. 

### Responsible AI assessment
- **Potential harms or affected users:** Our founder is a nonprofit organization that is looking for grant opportunities. If our AI model incorrectly ranks the grants or overlooks some grants, it could miss potential funding sources that could be crucial to Ardook. 
- **Privacy and data handling:** We should only be focusing on grant descriptions, eligibility requirements, and funding amounts, like location and mission for relevant grants. However, we will not be asking for sensitive info like personal info or anything that could be a risk.  
- **Reliability and unsupported claims:** We use keyword matching and semantic similarity, but if a score is high, it does not mean it is a good fit, and we should always update the grant information, whether it is current or the grant deadline or such has already passed, so the ranking that the model gives should serve as a recommendation. 
- **Fairness, accessibility, and usability:** Our model could overlook certain grants due to the wording of the grants, language, and criteria. So our multilingual model of BGE-M3 should be able to improve matching, and the results should be presented in a user-friendly way. 
- **Human oversight:** For the grant recommendations from the model, the users should themselves verify the grant and verify the eligibility, description, and etc. 
- **Remaining limitations:** Our model is still in progress, I would say. The ranking might be outdated or incomplete, which might need updating from time to time. So, there might need more testing or real-world deployment. 

### Final improvements and outcomes
| Feedback / issue | Change made | Worked? (Yes / Partly / No) | Evidence | Remaining limitation |
|---|---|---|---|---|
| Model was not properly addressing grant disqualifiers (such as a funding/regional disqualifier) | Added a new function to address these factors | succcessful | commit 738943b71008c8defbbba361660159e8195c4f57 | has not been tested on foreign lanuage grants |

### Individual contributions during that week
| Member | Final implementation / evaluation / documentation contribution | Result (worked / partly / failed) | Evidence | Reflection / remaining work |
|---|---|---|---|---|
| Flora Li | Final Implementation will be done by the end of this week, documentation contribution is I filled out the Peer Testing |Worked| https://github.com/SCU-CSEN166/ArdookA1/blob/main/floralifolder/Hidden_Test_Results_FloraWeek9.txt| Combining models with Emily |
| Avner Chen | Created synthetic/multilingual test examples and tested final pipeline | Worked | Avner_Chen_test_grants.xlsx, Avner_Chen_test_ranked_12.xlsx, Avner_Chen_Pipeline_Testing.ipynb | Make presentation and update README |
|Emily Ramos | Assisted A4 with testing of our model, combined code from me and Flora's baselines in order to create a staged retrieval-and-reranking/enrichment pipeline| Worked | Final model outputs and evaluation metrics are in grant_recommendations_metrics_gated(FINAL).csv, grant_recommendations_predictions_gated(FINAL).xlsx | Updating README file to be clearer to a broader audience | 


### Final submission checklist
- [ ] Code and final system/prototype are in the repository
- [ ] Setup and run instructions are complete and tested
- [ ] Data sources, model versions, and dependencies are documented
- [ ] Evaluation results are reported and compared with the baseline
- [ ] Important failures and limitations are explained
- [ ] Hidden-test and peer-feedback findings are addressed
- [ ] Responsible AI considerations and human oversight are discussed
- [ ] Every team member's contributions are documented for every week

**Final commit / release:** Final model outputs and evaluation metrics are in grant_recommendations_metrics_gated(FINAL).csv, grant_recommendations_predictions_gated(FINAL).xlsx

---

## Setup and Reproducibility (keep updated)

### Repository structure
```text
finalpipeline/
├── README.md
├── requirements.txt
├── scripts/
│   ├── train_cross_encoder.py
│   ├── run_ranking.py
│   └── run_evaluation.py
└── src/
    └── grantpipeline/
        ├── cross_encoder.py
        └── io.py
```

# Requirements/Setup
Python 3.9+

## Clone Repository
```bash
gh repo clone SCU-CSEN166/ArdookA1
cd ArdookA1
```

## Install dependencies
```bash
pip install -U torch transformers sentencepiece sentence-transformers FlagEmbedding pandas numpy scikit-learn openpyxl langdetect
```
# Step-by-Step Usage
## #1. Fine-tune Cross-encoder 

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_cross_encoder.py \
  --data-file cross_encoder_training_ready.xlsx \
  --fallback-file synthetic_grant_recommendations_balanced_120.xlsx \
  --base-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --output-dir ./grant_cross_encoder_finetuned \
  --batch-size 8 \
  --epochs 3 \
  --warmup-steps 10 \
  --test-size 0.2 \
  --seed 42
```
Expected output: 
./grant_cross_encoder_finetuned/: Saved model checkpoint directory containing config.json, model weights (model.safetensors or pytorch_model.bin), and tokenizer files (tokenizer.json, vocab.txt, tokenizer_config.json, special_tokens_map.json).

## #2. Run Combined Translation, Retrieval & Reranking
Run translate.py against any grant spreadsheet in finalpipeline/. There is an option to run purely for English grants and one for foreign language grants. 

Option A: English Grant Tracker (MiniLM + Eligibility Filter + Cross-Encoder)
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_ranking.py "Copy of Ardook_Data_All_Grant_Recommendations_UPDATED_v3.xlsx" \
  --sheet-name "Grant Tracker" \
  --retriever-mode minilm \
  --only-applicable \
  --top-k-rerank 25 \
  --cross-encoder-path ./grant_cross_encoder_finetuned \
  --output-path tracker_ranked_combined.xlsx \
  --profile "We are an early-stage, women-led technology startup and social impact venture with branches in Armenia, Georgia, and the US focused on digital accessibility, caregiver support, and inclusive software tools."
```

Option B: Multilingual or Custom Grant Sheet (NLLB-200 Translation + BGE-M3 + Cross-Encoder)
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_ranking.py Avner_Chen_test_grants.xlsx \
  --translate \
  --cache-path .cache/translations.json \
  --retriever-mode bge_m3 \
  --cross-encoder-path ./grant_cross_encoder_finetuned \
  --output-path ranked_grants_combined.xlsx \
  --profile "We are a women-led NGO in Armenia focused on gender equality, women's rights, women's empowerment, and supporting women and girls through social, educational, and community-based initiatives."
```
Expected Outputs:

tracker_ranked_combined.xlsx or ranked_grants_combined.xlsx (or --output-path): Ranked spreadsheet containing:
- Normalized grant columns (program, requirements, grant_type, amount, deadline, status, fit_rationale, disqualifier, link, grant_text)
name_english and requirements_english (when --translate is enabled)

- First-stage retrieval columns (application_status, matched_keywords, retriever similarity scores)
Second-stage Cross-Encoder columns (rerank_rank, cross_encoder_score, predicted_fit_id, predicted_fit, utility)
.cache/translations.json (when --translate is enabled): Persistent JSON cache of NLLB-200 translations reused automatically on subsequent runs.

## #3. Evaluate Model Performance
Run scripts/run_evaluation.py against a labeled test dataset to generate row-level predictions and summary classification metrics. Strict eligibility gating (filtering closed rounds and nonprofit-only calls) is enabled by default; pass --no-strict-eligibility to disable it.

Autotuned threshold:
```bash
PYTHONPATH=src python3 scripts/run_evaluation.py \
  --test-file "Copy of Ardook_Data_All_Grant_Recommendations_UPDATED_v3.xlsx" \
  --sheet-name "Grant Tracker" \
  --model-path ./grant_cross_encoder_finetuned \
  --profile combined \
  --tune-threshold \
  --predictions-out grant_recommendations_predictions_gated.xlsx \
  --metrics-out grant_recommendations_metrics_gated.csv
```
Expected Outputs:
- hidden_test_predictions.xlsx (or --predictions-out): Row-level predictions including rerank_rank, cross_encoder_score, predicted_fit_id, predicted_fit (Poor, Moderate, Strong, Excellent), utility (Useful vs. Not Useful), and ground-truth labels (if present).
- hidden_test_metrics.csv (or --metrics-out): Summary table containing: Multi-class / Ordinal Metrics: Accuracy, Balanced Accuracy, Macro F1, Quadratic Weighted Kappa, Macro ROC-AUC; Binary Viability Metrics: Precision, Recall, and F1 for Strong/Excellent vs. Poor/Moderate; Error Analysis: Poor-fit false-positive rate (or predicted class distribution counts when ground-truth labels are omitted)

### Troubleshooting

Changing the grant spreadsheet: Pass any .xlsx or .csv path via --test-file (in scripts/run_evaluation.py) or as the positional input argument (in scripts/run_ranking.py). grantpipeline/io.py automatically maps common column variations (such as Program / Grant Name / Title and Core Requirements / Requirements).

Changing the organizational profile: Pass --profile combined, --profile ardook, --profile ardook_data, or a custom profile string on the command line—no code edits required.

No GPU available: Omit CUDA_VISIBLE_DEVICES=0 when running on CPU/macOS; PyTorch and sentence-transformers will automatically fall back to CPU.

Excel read/write errors (Missing optional dependency 'openpyxl'): Run pip install openpyxl and re-run the command.

