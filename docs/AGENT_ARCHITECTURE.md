# NEXUS agent architecture

## Request flow

1. The deterministic task planner classifies a request as general, research, programming or calculation.
2. The model router selects task-specific generation settings. At present, Qwen3 0.6B is the only installed language model; arithmetic is handled by a deterministic calculator.
3. The skill registry supplies specialist instructions for research, programming, mathematics and general tasks.
4. The allow-listed tool registry exposes calculator, knowledge search, public web search and bounded research ingestion. It deliberately does not expose a shell, arbitrary Python execution or arbitrary filesystem access.
5. The assistant retrieves approved long-term memories and saved knowledge, then passes bounded context to the local model.
6. Web-search results are cached in SQLite with a TTL. Feedback is stored as aggregate ratings and is not automatically used for training.

## Semantic retrieval

The dense index is stored in the existing SQLite knowledge database. The default embedding model is multilingual MiniLM and runs on CPU. It is not downloaded or indexed during normal chat. Open the Learning Center and choose **Build semantic index** to download the model and index up to 5,000 pending chunks per run. Repeat if more remain.

A cross-encoder reranker is optional and disabled by default because it adds another model download and CPU/RAM load. To enable it, set:

```text
NEXUS_ENABLE_RERANKER=1
NEXUS_RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
```

The reranker runs on CPU. If it fails to load, dense retrieval continues without it.

## Memory and feedback

Long-term memory is opt-in. The app only saves entries added in the Learning Center; it does not silently extract personal facts from conversations. Entries can be listed and deleted. Thumbs-up/down feedback is stored separately. A user can submit a corrected answer; corrected examples appear in a review queue and enter the LoRA dataset only after explicit approval.

## Documents and images

TXT, Markdown, PDF and DOCX uploads are text-extracted locally and stored in the knowledge base. Uploads are limited to 10 MB; PDF extraction is limited to 100 pages and extracted text is capped.

Image question-answering is an optional separate CPU model. Configure `NEXUS_VISION_MODEL=Salesforce/blip-vqa-base` and restart the API. It is a compact VQA adapter, not a general multimodal foundation model; quality for Russian questions can be limited. Audio transcription is not implemented in this iteration.

## Hardware and limitations

- Embedding and optional reranking run on CPU to avoid competing with the 4 GB-class GPU budget.
- The default generator remains Qwen3 0.6B. The model router changes prompts and generation parameters, but it does not create extra specialist weights.
- Tool selection is deterministic and conservative; it is not an unrestricted autonomous agent.
- Feedback is collected but does not directly train model weights.
- Semantic retrieval requires an initial model download and explicit indexing.
- The optional vision model is not loaded until an image question is submitted.
