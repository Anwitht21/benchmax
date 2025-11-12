# BenchMax 

## Pipelines

### 1. Baseline (`baseline.py`)
**Strategy**: Mimics as closely to the AA evals as possible

- **Model**: DeepSeek v3.2
- **Samples**: K=1 (single inference)
- **Temperature**: 0.6
- **Features**:
  - Minimal prompt engineering
  - Direct question answering
  - No system prompt (following AA approach)

**Use Case**: Establishing performance floor and comparing against more sophisticated methods.

---

### 2. Self-Consistency (`main.py`)
**Strategy**: Sample multiple times and vote on the majority answer

- **Model**: DeepSeek v3.2
- **Samples**: K=5
- **Temperature**: 0.6
- **Features**:
  - 5 independent samples
  - Majority voting wins
  - Basic Chain-of-thought prompting

**Use Case**: Improving reliability through consistency checking across multiple reasoning paths.

---

### 3. Few-Shot CoT (`few_shot_main.py`)
**Strategy**: Combine few-shot learning with multiple chain-of-thought strategies

- **Model**: DeepSeek v3.2
- **Samples**: 2 few-shot + 3 CoT variations = 5 total
- **Temperature**: 0.1
- **Features**:
  - 3 curated few-shot examples --> has some common mistakes
  - Multiple CoT strategies:
    - Structured step-by-step solution
    - Elimination method
    - Error prevention
  - Avoiding unit conversion errors, sign errors, and negation words

**Use Case**: Contextualizing the model through examples and diverse reasoning approaches.

---

### 4. Knowledge Generation (`knowledge_gen.py`)
**Strategy**: Generate relevant knowledge before answering

- **Model**: DeepSeek v3.2
- **Samples**: K=5
- **Temperature**: 0.6
- **Features**:
  - Two-stage prompting:
    1. Generate relevant scientific knowledge/context
    2. Use that knowledge to answer the question
  - Forces model explicit retrieval of domain knowledge
  - Self-generated context for reasoning

**Use Case**: Domain expertise and contextual understanding before problem-solving.

---

### 5. Answer Verification (`verifier.py`)
**Strategy**: Use a secondary model to verify answers

- **Primary Model**: DeepSeek v3.2 (K=5 samples)
- **Verifier Model**: Moonshot Kimi K2 Thinking
- **Verification Trigger**: Entropy > 1.0 --> uncertainty indicator 
- **Features**:
  - Initial majority vote from primary model
  - Secondary verification for high-disagreement cases
  - Re-evaluation by verifier model

**Use Case**: Double-checking uncertain predictions with an independent reasoning model.

---

### 6. Multi-Model Voting (`voting.py`)
**Strategy**: Aggregate across different model architectures

- **Models**:
  - GPT-OSS 120B (K=5)
  - DeepSeek v3.2 (K=5)
- **Total Votes**: 10
- **Temperature**: 0.6
- **Features**:
  - Multiple model perspectives
  - Cross-model consensus
  - Architecture diversity for best coverage

**Use Case**: Leveraging different models' strengths through voting.

---

### 7. Wikipedia Context (`wikipedia.py`)
**Strategy**: Augment questions with external knowledge from Wikipedia

- **Model**: DeepSeek v3.2
- **Samples**: K=5
- **Temperature**: 0.6
- **Features**:
  - Wikipedia search and retrieval
  - Context injection before reasoning

**Use Case**: Providing context to each problem and reducing hallucination risk.

---

### 8. Advanced Multi-Model Ensemble (`multi_model_.py`)
**Strategy**: Multi-stage reasoning with custom model activation

- **Primary Model**: DeepSeek v3.2
- **Secondary Models**: Moonshot Kimi K2 (non-thinking), GPT-OSS 120B
- **Arbitrator**: DeepSeek v3.2
- **Features**:
  - **Stage 1**: Initial sampling (K=2) + verification (K=2) from primary model
  - **Stage 2**: Secondary models activated if:
    - Consensus < 70% threshold
    - ≥ 2 different answers
  - **Stage 3**: Arbitration if disagreement persists
    - Referee model evaluates all reasoning from given samples
    - Makes independent judgment
  - Multiple advanced prompting strategies:
    - Systematic approach
    - Reverse engineering
    - Error prevention
    - Teaching explanation
    - Dual-method verification
  - Temperature variation: 0.05 (initial) → 0.08 (secondary)

**Use Case**: Maximum accuracy on difficult questions

---

### 9. Orchestrator Pipeline (`orchestrator.py`)
**Strategy**: Meta-cognitive orchestration with diverse strategic approaches

- **Orchestrator Model**: GPT-OSS 120B
- **Executor Model**: DeepSeek v3.2
- **Samples**: K=3 (with temperature diversity)
- **Features**:
  - **Two-stage architecture**:
    1. Orchestrator analyzes question and generates solving strategy
    2. Executor follows strategy to solve the problem
  - Temperature-diverse orchestration
  - Actionable prompt generation (3-4 actionable steps)
  - Majority voting across diverse strategic approaches
  - Strategy-guided problem solving

**Use Case**: Combines meta-cognitive reasoning with diverse tactical approaches.

---

## Results

Results are stored in `runs/` directory as CSV files.

### Performance

| Pipeline | Accuracy |
|----------|----------|
| **Orchestrator** | **80.81%** |
| Advanced Multi-Model | 80.30% |
| Verifier | 78.28% |
| Few-Shot CoT | 77.78% |
| Knowledge Generation | 77.27% |
| Multi-Model Voting | 74.75% |
| Baseline | 71.72% |
| Wikipedia Context | N/A |

## Config

```bash
OPENROUTER_API_KEY=<your-key>
GROQ_API_KEY=<your-key>  # not strictly required
```

## Running Pipelines

```bash

pip install -r requirements.txt
source venv/bin/activate

python baseline.py
python main.py
python few_shot_main.py
python knowledge_gen.py
python verifier.py
python voting.py
python wikipedia.py
python multi_model_.py
python orchestrator.py
```

## References
https://www.promptingguide.ai/