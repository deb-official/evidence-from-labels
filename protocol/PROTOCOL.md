# Protocol

This file, the run list ([runs.tsv](runs.tsv)) and the code that judges the runs ([rules.py](../src/evidence/rules.py)) were fixed before the runs were made. [lock.json](lock.json) holds their sha256 and the sha256 of every file that decides what a run does. CI recomputes them on every push.

## Question

A model is trained with reinforcement learning to check a diagnosis code against a clinical note and to quote the words of the note that support it. Nobody has marked which words those are. The only labels are which codes each training note has. PLANT's statistic turns those labels into a weight for every word of a note: how much the word's presence tells about the code's presence, over the other training notes. Used as the reward for the quotes, does it teach the model to quote what human annotators marked as the evidence?

## Set-up

**Data.** CodiEsp (version 1.4, CC BY 4.0): 1,000 Spanish clinical case reports coded with ICD-10, split by its authors into 500 training, 250 development and 250 test notes. For every diagnosis code of a note, annotators marked the text that supports it. Training reads only the training notes, and only the human arm (below) reads their evidence spans. Outside training, the spans are read by the evaluations (development and test notes) and by the untrained model's numbers on how the scores rank replies (training notes; see Runs).

**Items.** One item is a note and one proposed diagnosis code, with the code's Spanish and English description. Every code of a note gives an item whose answer is yes, and a sibling that the note lacks gives one whose answer is no: another code of the same 3-character category when there is one, else of the same block (A2x), drawn with a fixed seed. Codes without a description in the official code list (about 4% of the pairs) are left out. Training has 10,815 items, development 5,142 and test 5,397, half of each with the answer yes.

**Prompt and reply.** The system prompt asks the model to say whether the case supports the code and, if it does, to quote the words that show it exactly as they are written. The reply has two lines, `Verdict: yes` or `no`, and after `Evidence:` one or more quotes in double quotes, separated by `|`. Reasoning is switched off. Replies are sampled at temperature 1 from the whole vocabulary in training, and greedy in every evaluation.

**Gate.** A reply passes when its verdict is right and, for a yes, it has at least one quote and every quote occurs in the note (runs of white space match any run of white space; case and punctuation must match).

**Training.** GRPO with one update per batch: 32 training items, taken without replacement in an order fixed by the run's seed (a new order after each pass), and 8 replies to each, sampled at temperature 1, at most 128 tokens long. The advantage of a reply is its reward minus the mean reward of its item's 8 replies, divided by their standard deviation plus 10⁻⁴; an item whose 8 replies are rewarded alike teaches nothing. The loss is minus the advantage times the log-probability of each reply token, averaged over all the reply tokens of the batch. The model is Qwen3-4B at a pinned revision, in bfloat16, with a LoRA of rank 16 (α = 32) on every linear layer of every block, drawn from the run's seed; AdamW, learning rate 5·10⁻⁵, no weight decay, gradients clipped at norm 1. A run makes 150 updates. Settings that change memory use only (gradient checkpointing, how many tokens go into one forward pass) change nothing else, up to rounding.

## Rewards

Every arm gives 1 for a reply that passes the gate and 0 otherwise. For a reply that passes on an item whose answer is yes, the arms add a score q of its quotes in [0, 1]:

| arm | q | reads |
|---|---|---|
| codes | none | the codes of the notes |
| plant | soft F1 of the quotes against the note's information-gain peak (below) | the codes of the training notes |
| permuted | the same, with information gain computed after the training notes' code sets have been shuffled among the notes (seeded by the run) | the same, with the link between words and codes broken |
| human | character F1 of the quotes against the human evidence for the code | the evidence spans of the training notes |

**Information gain.** Words are runs of letters and digits, in lower case and with accents removed; the vocabulary is the words in at least 2 training notes. For a training note and a code, each word's information gain about the code's presence is computed over the other 499 training notes (leave one out), with a negative sign when the word makes the code less likely. The note's weight of a word is its positive gain divided by the largest one in the note. The peak is the note's words of weight at least 0.5. For quotes Q, precision is the mean weight of the quoted words (0 for a word outside the vocabulary), recall is the weight of the peak's words that Q quotes over the weight of the whole peak, and q is their harmonic mean. When no other training note has the code, or no word has a positive gain (999 of 5,639 training pairs), the item gets no q.

**Character F1 against human evidence.** A code can have several annotated mentions in a note, and a mention can be in several pieces. The score is the best, over the mentions, of the character F1 between the quoted characters and the mention's characters, each quote taken at its occurrence that covers most of that mention.

## What is measured

On every item of a split, with greedy replies:

- *Quote F1*, the main measure: over the items whose answer is yes, the reply is begun for the model as `Verdict: yes` and `Evidence:`, and the model writes the quotes. The measure is the character F1 of those quotes against the human evidence, and 0 if one of them is not in the note. It measures the quotes alone: no verdict comes into it.
- *Accuracy*: share of right verdicts, in the model's own replies.
- *Evidence F1*, end to end: over the items whose answer is yes, the character F1 of the quotes of the model's own reply when the reply passes the gate, and 0 when it does not. It is high only if the model says yes when it should, quotes the note exactly, and quotes what the annotators marked; so it also rewards saying yes more often.
- *Peak F1*: evidence F1 with PLANT's soft F1 against the peak (weights from all 500 training notes) in place of the character F1, over the items that have weights.
- *Words quoted*: the median number of words quoted by replies that pass the gate on items whose answer is yes.

Quote F1 is the main measure because of the exploratory runs made before the lock (seed 0, evaluated on 500 development items, not reported): they showed that evidence F1 also moves with how often a model says yes. The arm that rewards only the verdict raised its recall on the development items to 0.91 after 40 updates, and its evidence F1 with it, while the quotes of its replies that passed were worse than those of the plant and human arms (character F1 0.61 and 0.64 after 40 and 60 updates, against 0.77 to 0.81). Those runs were one of each arm on Qwen3-4B for 60 updates and one each of human and plant for 150, which set the length of training (the permuted run and the 150-update plant run had not finished at the lock); and runs of Qwen3-1.7B, which was dropped: before training it said yes to 13% of the right codes, and at the learning rate used here it learned to say no to everything.

Every run is evaluated on all the test items once, at its end. Along the way it is evaluated on the same 1,000 development items (drawn once with a fixed seed) every 25 updates; those evaluations are for the figure and decide nothing.

## Statements

Each statement compares arms of Qwen3-4B by their quote F1 (accuracy for 4, evidence F1 for 5) on all the test items at the end of training, with the runs' seeds as the cases. Arm A *beats* arm B when every run of A scores higher than every run of B and their means differ by at least 0.05. With five runs an arm, the first happens by chance 1 time in 252 when the arms do not differ. A statement *fails* when the means point the other way, as below, and is *undecided* otherwise. [rules.py](../src/evidence/rules.py) is the exact form.

| | statement | holds | fails |
|---|---|---|---|
| 0 | human beats codes: a control, that quote F1 can tell better quotes at all | human beats codes | human's mean is not above codes' |
| 1 | plant beats codes: the label-only reward teaches better evidence than the gate alone | plant beats codes | plant's mean is not above codes' |
| 2 | plant beats permuted: what teaches is the link between words and codes, not the form of the reward | plant beats permuted | plant's mean is not above permuted's |
| 3 | half of the human gain: plant goes at least half of the way from codes to human | (plant − codes) / (human − codes) ≥ ½, means | the share is below ¼ |
| 4 | verdicts kept: the reward for quotes costs plant no accuracy | plant's mean accuracy is at most 0.02 below codes' | it is 0.05 or more below |
| 5 | plant beats codes end to end: better quotes show in the task's own measure, evidence F1 | plant beats codes, by evidence F1 | plant's mean evidence F1 is not above codes' |

Statement 3 is undecided if human's mean is not above codes'. Only runs that finished count; a run that fails is run again with the same arguments, and none is left out.

## Runs

[runs.tsv](runs.tsv), 21 runs on one H200 each: 5 of each arm (seeds 11 to 15) and the model before training (`untrained`: its greedy replies to every test item, and 8 sampled replies to each of 300 training items whose code is right, for the README's numbers on how the scores rank replies against the human evidence; it decides no statement). The seed fixes the adapter's start, the order of the items, the sampling, and for the permuted arm the shuffle.

## Changes after the lock

Protocol v2 (protocol/v2/PROTOCOL.md) was fixed on 2026-12-13, in the commit that adds protocol/v2/lock.json, before any
run in its held-out settings. It changes nothing here: v1's statements, their pass marks and their verdicts stand as
fixed, judged on the 20 runs released as v0.1.0 (code id 55b8237bbd12574d). Ten files that this lock names have
changed since, for v2: src/evidence/{data,evaluate,items,lm,models,plant,prompt,score,train,untrained}.py. v2's lock
names their new versions, and scripts/ci/check_lock.py checks these ten as they stand in this lock's commit, 784cfc7,
and every other file this lock names as it stands now.
