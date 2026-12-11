Halden Credit: Automated Complaint Desk Triage (Tier C Evaluation)


Situation

Halden Credit currently relies on manual triage to route incoming customer complaints across eight support desks (Credit reporting, Debt collection, Bank and transfers, Cards, Mortgage, Student loan, Vehicle loan, and Other lending). Misrouted complaints sit idle in the wrong queue while regulatory response timers continue running.
An audit of 20,000 historical CFPB complaints (halden_sample.csv) revealed three operational realities:
1. Severe Class Imbalance: Credit reporting accounts for 60.43% (12,086 rows) of all volume, whereas Other lending represents just 1.48% (295 rows). Any production router must beat the 60.43% majority-desk baseline and maintain strong Macro-F1 across small desks.
2. Privacy Masking & Length: Complaints have a median length of 141 words (90th percentile: 422 words), and 84.95% contain XXXX redaction tokens.
3. Hidden Template Repetition: While there are 0 exact character-for-character duplicates, 3,858 rows (19.3%) share identical normalized 80-character opening templates (including 651 near-identical Fair Credit Reporting Act letters).

What I built

To evaluate classical machine learning against generative AI under identical conditions, I built two routers and tested both on a frozen, balanced 40-complaint holdout set (eval40.csv, 5 complaints per desk, generated via make_eval40.py with learner ID fde-01):
1. Classical Router (TF-IDF + Logistic Regression): Trained on a stratified 80% split (16,000 rows, random_state=42) using word unigrams/bigrams (max_features=25,000, sublinear_tf=True) and balanced class weights (class_weight="balanced"). On the 4,000-row validation holdout, it reached 83.65% accuracy and 0.7387 Macro-F1 in 16.6s, with all parameters, metrics, and an 8×8 confusion matrix logged to MLflow (./mlruns).
2. LLM Router (Zero-Shot Prompt v1): Built a structured prompt defining Role, Task, scope boundaries for all 8 desks, and a strict single-label output constraint, paired with a deterministic Python parser (parse_desk()) that normalizes whitespace/punctuation and flags non-matching outputs as UNPARSEABLE. Across 40 evaluation calls (gemini-3.5-flash-lite for rows 1–16, openai/gpt-oss-120b on Groq after hitting Gemini's free-tier RPM ceiling on call 17), it achieved 0/40 unparseable replies (total Tier C budget used: 44/50 calls).

Results


Metric	Classical Router (TF-IDF + LogReg)	LLM Router (Zero-Shot Prompt v1)
Accuracy on eval-40 (n=40)
	62.50% (25/40)	57.50% (23/40)
Macro-F1 on eval-40 (n=40)
	0.6290	0.5786
Misroutes per 1,000 complaints
	375 misroutes	425 misroutes
Unparseable replies (out of 40)
	0 / 40 (deterministic)	0 / 40
Setup / Training time
	16.6s (local CPU)	0s training (prompt design)
Inference time per 1,000 complaints
	~1.4s total	~1,329.0s (~22.2 mins serial)
Runtime cost per 1,000 complaints
	$0.00 (local compute)	Free-tier rate capped / paid tokens

• Key Observation & Queue Impact: On the balanced eval-40 benchmark, the Classical Router outperforms the zero-shot LLM by +5.00 percentage points (62.50% vs. 57.50%), leaving 50 fewer complaints per 1,000 sitting in the wrong queue (375 vs. 425) while running ~950× faster locally.
• LLM Failure Mode & Task Gate Fix: Of the LLM's 17 errors on eval-40, 10 were false Credit reporting predictions (0.333 precision)—the model over-indexed on credit-impact keywords instead of the underlying loan product. Inspecting complaint_id: 7556942 (an unsolicited loan decline from direct installment lender Explore Credit, true desk Other lending) exposed two prompt flaws: (1) no priority rule distinguishing direct lenders from credit bureaus, and (2) an overly broad Credit reporting scope that captured any "unfamiliar inquiry." Adding explicit direct-lender vs. credit-bureau tie-breaker rules in Prompt v2 corrected 7556942 from 'Credit reporting' to 'Other lending'.

What I would deploy

I recommend deploying the Classical Router (TF-IDF + Logistic Regression) immediately for Halden Credit's production triage. It delivers lower queue misroutes (375 vs. 425 per 1,000), sub-second batch throughput (~1.4s per 1,000 complaints), zero external API latency or rate-limit exposure, and deterministic output formatting.
Reversing Number: I would reverse this decision and switch to (or introduce) the LLM Router only if an updated few-shot prompt achieves Macro-F1 ≥ 0.72 on eval-40 (cutting misroutes below 280 per 1,000, at least 95 fewer misroutes than the Classical Router) and asynchronous batching keeps p95 latency under 2 seconds per complaint.

Risks

1. Small Evaluation Sample (n=40): Each complaint on eval-40 shifts accuracy by 2.5%, so a 2-complaint gap (25/40 vs. 23/40) carries wide statistical variance.
2. Overlapping Product Boundaries (Cards vs. Bank and transfers & Other lending): Both routers scored 0.444 F1 on Cards on eval-40, and the Classical Router achieved only 0.397 F1 on Other lending on the 4,000-row validation set due to sparse training volume (1.48%).
3. External API Rate Limits: Running just 17 consecutive calls triggered a 429 RESOURCE_EXHAUSTED RPM limit on Gemini's free tier, proving that single-provider LLM routing without fallback or rate-limit queuing is fragile in production.

What I would monitor

In Week 1 post-launch, the single metric I would watch daily is the Manual Desk Re-Route Rate (Correction Rate by Desk)—the percentage of tickets that support agents manually transfer out of their assigned queue after initial automated triage. Unlike offline accuracy, this live operational metric immediately reveals whether real-world misroutes exceed our expected ~16–38% baseline and pinpoints which specific desk (such as Other lending or Cards) needs human-in-the-loop review rules first.