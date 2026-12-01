# BabyVision, visual tracking

Each task is one image and one question about it, from BabyVision's Visual Tracking category (subtypes Maze and
Connect the lines): follow a path or a line through the picture and report where it leads. Some questions are
multiple choice, others want a short answer.

## The acting agent

A fixed multimodal model (GPT-5.6, reasoning effort xhigh) in a chat-completions tool-calling loop. For every task it
receives:

- as its system message, the adapter's `ADAPTER.md`, verbatim and nothing else;
- as its first user message, the official question text (with its choices and the instruction to answer in
  `\boxed{}`), a short runtime contract (the image size, the tools offered, the call budget), then the image.

It may make at most 12 model calls per task. A reply without a tool call ends the task; on the 12th call no tools are
offered and an answer is asked for. Its answer is the last `\boxed{...}` of its final reply.

The adapter's other files reach the agent only as tools declared in the adapter's `exports.yaml` (`tools`: Python
functions inside the adapter). A tool receives only the arguments the model passes, runs in a sandbox holding the
adapter's own files (no network, not the image), and its result reaches the model as text.

## Scoring and feedback

BabyVision's official scoring: the extracted answer is correct if it exactly matches the reference after the official
normalisation, or if the official LLM judge says it is equivalent. Score 1 or 0. The feedback says `correct`, or
`wrong` with the answer the reply gave; it never contains the correct answer.
