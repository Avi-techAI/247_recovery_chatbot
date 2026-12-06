# 🚗 Hybrid RAG Support Bot for Recovery 24x7 Scotland

A customer-support chatbot for **[Recovery 24x7 Scotland](https://recovery247scotland.com)**, a 24/7 car and mini van recovery service in Glasgow. It answers customer questions from the company's chatbot knowledge base (an 8-page PDF). It combines **keyword search (BM25)** and **semantic search (FAISS)** with **Reciprocal Rank Fusion**, then generates grounded answers with **Qwen 2.5**. All of it runs on a free Google Colab GPU.

> Hybrid retrieval found the right passage **first** for 65% of test questions, compared with 35% for keyword search alone and 60% for semantic search alone (MRR 0.75 vs 0.59 / 0.68).

![Chat demo](images/app.png)

---

## The use case

Customers who contact a recovery company are often stressed and standing at the roadside. They type questions like *"my car's conked out on the M8, can you come?"* or *"how long will I be waiting?"*. The bot needs to:

- answer instantly, 24/7, using **only** the company's approved information (coverage area, vehicles accepted, payment, what to do after an accident)
- understand both exact terms ("M77", "V5C", "EV") and everyday wording ("my battery died", "loan car")
- say it doesn't know, and give the phone number, rather than invent an answer

The knowledge base contains a Q&A section, business facts and rules for the chatbot. The PDF itself is not included in this repository.

## What it does

1. **Loads a PDF** and keeps the page number of every passage.
2. **Splits it into chunks** of ~800 characters, with a 100-character overlap.
3. **Searches in two ways at once:**
   - **Keyword search (BM25):** finds chunks that contain the exact words in the question. It's good for codes and names such as "M74".
   - **Semantic search (FAISS + all-MiniLM-L6-v2 embeddings):** finds chunks with a similar *meaning*, even when the words differ ("How long will I wait?" → "We usually reach customers within 30 to 60 minutes").
4. **Merges both result lists** with Reciprocal Rank Fusion (RRF), written from scratch.
5. **Generates an answer** with Qwen2.5-1.5B-Instruct, using *only* the retrieved chunks. If the answer isn't there, it says it doesn't know.
6. **Keeps the customer view clean.** Page citations are shown in a separate developer panel.

**Developer view.** For each answer, it shows the model's page citation and the chunks retrieved by hybrid search, with their RRF scores:

![Developer view](images/dev_view.png)

## Pipeline

```mermaid
flowchart LR
    A[PDF] --> B[PyPDFLoader<br/>pages + page numbers]
    B --> C[Text splitter<br/>800 chars, 100 overlap]
    C --> D[BM25 index<br/>keyword search]
    C --> E[FAISS index<br/>MiniLM embeddings]
    Q[User question] --> D
    Q --> E
    D -->|top 5| F[Reciprocal Rank Fusion]
    E -->|top 5| F
    F -->|top 5 chunks + pages| G[Qwen2.5-1.5B-Instruct]
    G --> H[Answer for the customer]
    G --> I[Citations in the developer view]
```

## Why Reciprocal Rank Fusion?

BM25 scores and FAISS distances use different scales, so they can't simply be added together. RRF uses only each chunk's **rank** in each list:

```
score(chunk) = Σ  1 / (60 + rank)
```

A chunk that both methods rank highly rises to the top. Real example from this project, for *"How long will I have to wait for the truck?"*:

| Method | Rank of the correct chunk |
|---|---|
| Keyword (BM25) | 5th |
| Semantic (FAISS) | 2nd |
| **Hybrid (RRF)** | **1st** |

## Results

I evaluated retrieval on **20 test questions**, written the way customers actually type ("I put diesel in my petrol car", "My battery is dead, can you give me a boost?"). Each question has a known answer passage. A method scores a hit if that passage is among its retrieved chunks.

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Keyword (BM25) | 35% | 80% | 90% | 0.59 |
| Semantic (FAISS) | 60% | 75% | 80% | 0.68 |
| **Hybrid (RRF)** | **65%** | **90%** | **90%** | **0.75** |

- **Hit@k:** the correct passage is in the top *k* results.
- **MRR (Mean Reciprocal Rank):** 1 for 1st place, ½ for 2nd, ⅓ for 3rd, and 0 for a miss, averaged over all questions.

**What the per-question results show:**
- Semantic search missed exact-term questions ("Can you pick me up on the **M74**?").
- Keyword search ranked paraphrased questions low ("My **keys are stuck** inside the car").
- Hybrid recovered both kinds.

![Evaluation table](images/results.png)

## Limitations and next steps

- **Small test set:** 20 questions on one 8-page document, so the numbers are indicative rather than definitive.
- **Vocabulary gaps:** all three methods missed "puncture" (the document says "flat tyre") and "loan car" (the document says "courtesy car"). Next step: query expansion using the synonym list in the knowledge base.
- **A small LLM:** Qwen2.5-1.5B sometimes cites the wrong page or mixes two answers. Next step: try Qwen2.5-3B-Instruct, which still fits on a free T4 GPU.

## Tech stack

LangChain · FAISS · rank_bm25 · sentence-transformers (all-MiniLM-L6-v2) · Hugging Face Transformers (Qwen2.5-1.5B-Instruct) · Gradio · Google Colab (T4 GPU)

## How to run it

1. Open [`247Recovery_hybrid_rag_bot.ipynb`](247Recovery_hybrid_rag_bot.ipynb) in Google Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Avi-techAI/247_recovery_chatbot/blob/main/247Recovery_hybrid_rag_bot.ipynb)
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom. When asked, upload a PDF. The original knowledge base isn't included, but any text-based PDF works, such as an FAQ, a handbook or a policy document. For other documents, change `SYSTEM_PROMPT` in the notebook to describe your own use case.
4. The last cell launches the Gradio app and prints a public `gradio.live` link.

Requirements (installed by the first cell):

```
langchain langchain-community langchain-huggingface langchain-text-splitters
faiss-cpu pypdf rank_bm25 sentence-transformers transformers accelerate gradio
```

## Data and models

The knowledge base PDF belongs to Recovery 24x7 Scotland and is not included in this repository. The models are downloaded from Hugging Face under their own licenses: all-MiniLM-L6-v2 (Apache 2.0) and Qwen2.5-1.5B-Instruct (Apache 2.0).
