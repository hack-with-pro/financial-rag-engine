The Story of This Project

This project is a financial-document RAG engine. The easiest way to understand it is as a story about one document entering the system, being transformed into memory, and later returning as a cited answer. The system is not one big model. It is a pipeline of smaller parts, each with a specific job, and each part leaves a trace of what it did.

Chapter 1: The front door

The story begins in app.py. This file is the user-facing entrance. It launches the Streamlit app, sets the page layout, creates the engine, loads the document registry, and shows the sidebar. The sidebar is where the user uploads PDFs, Markdown files, or text files. It is also where the user can see a list of previously ingested documents and filter answers by company or period. In story terms, app.py is the receptionist at the desk: it greets the user, takes the file, and hands the work off to the internal specialists.

The main screen also stores the chat history in memory during the session. Every question and answer appears in the chat view, along with expandable panels for sources and the pipeline trace. That means the interface is not only a chat window; it is also a live dashboard for evidence and process.

Chapter 2: The conductor

Behind the front door is engine.py. This is the conductor of the whole system. It does not perform every task by itself. Instead, it creates the parser, metadata extractor, chunker, vector store, BM25 store, reranker, generator, tracer, registry, and audit logger, then connects them into a working pipeline.

When a document arrives, the engine sends it through the ingestion path: parse, extract metadata, chunk, index, and register. When a question arrives, it sends the question through guardrails, retrieval, reranking, generation, validation, and logging. The engine is the part that turns separate tools into one coherent machine.

The engine is also careful about observability. It creates a pipeline tracer for ingestion and another for querying, so every run has a step-by-step record of what happened and how long it took.

Chapter 3: Local-first behavior

A key design decision lives in config.py. The project is intentionally local-first. It checks environment variables such as LLAMA_CLOUD_API_KEY, GOOGLE_API_KEY, and COHERE_API_KEY. If those keys exist and the related libraries are installed, the system can use remote services for parsing, embeddings, generation, and reranking. If those keys are missing, the system falls back to local behavior.

This matters because it makes the project usable in a normal development environment. The system does not collapse when external APIs are unavailable. It degrades gracefully and keeps working, even if the answers are simpler or the parsing is less sophisticated.

Chapter 4: The document enters the building

The first real transformation happens in ingestion/parser.py. This file is the translator. It turns a raw file into a markdown-like representation that the rest of the system can reason about.

If the file is a PDF and remote parsing is enabled, the parser can use Llama Cloud. In that case it sends the file to the remote service, asks for markdown output, and tries to preserve page structure and tables. If remote parsing is not available, it falls back to pypdf and extracts text page by page. Each page gets a comment like <!-- PAGE: 5 --> so later stages can preserve page numbers in chunks and citations.

If the file is Markdown or text, the parser reads it directly. After parsing, it writes two artifacts to disk: the processed markdown file and a manifest file. The manifest records the document ID, source file name, page count, parser mode, and parse timestamp. In the story, this is the moment where the raw document becomes a recorded object instead of a temporary input.

Chapter 5: The detective studies the document

After parsing comes ingestion/metadata_extractor.py. This file is the detective. It looks at the parsed markdown and tries to infer structured facts about the document.

The metadata it tries to identify includes company name, ticker symbol, fiscal year, fiscal quarter, report type, filing date, and currency. If Google Gen AI is available, the extractor can ask a model to return JSON metadata. If not, it uses heuristic rules. It scans headings, ticker-like patterns, year and quarter references, date strings, currency symbols, and common report keywords such as 10-K or annual report.

This step does not need to be perfect. It only needs to be useful. Metadata helps the app group documents by company and period, and it helps the retrieval filters narrow the search later. In other words, the detective is not trying to win a legal case; it is trying to label the folder correctly.

Chapter 6: The document is cut into evidence

The next stage is ingestion/chunker.py. This is one of the most important parts of the entire system because it decides how evidence will be stored and retrieved.

The chunker first splits the document into sections using Markdown headers. It then examines each section block by block. When it sees a table, it tries to keep the table together instead of splitting it into pieces. That matters because financial answers often live in tables, and a broken table is much harder to search and much easier to misread.

The chunker also tries to keep prose reasonable in size. It uses token estimates to avoid chunks that are too large. If a block is too long, it can be split further into smaller segments. Every chunk gets metadata: chunk ID, source file, document ID, section hierarchy, page numbers, chunk type, token count, company name, and fiscal period.

This is the point where a large document stops being a wall of text and becomes a set of evidence-sized fragments that still know where they came from.

Chapter 7: The system learns how to read the fragments

The chunker depends on utils/text_processing.py. Those helpers teach the system how to understand the structure of financial text. They detect headers, recognize table separators, extract page markers, normalize whitespace, and tokenize financial language.

The tokenizer is intentionally different from a generic word splitter. It pays attention to financial patterns such as tickers, dates, percentages, and currency values. That helps the retrieval system keep financial terms intact instead of breaking them into useless parts. The utilities also provide cosine similarity and sentence splitting so the rest of the pipeline can compare text and break up long prose sensibly.

Chapter 8: The document gets two kinds of memory

Once chunks exist, they are stored in two retrieval systems.

The first is retrieval/vector_store.py. This store turns each chunk into an embedding and saves the chunk plus embedding on disk. Later, when the user asks a question, the query is embedded too, and the system compares the query vector to each chunk vector using cosine similarity. This is semantic search. It is strong when the question and the document use different words but mean the same thing.

The second is retrieval/bm25_store.py. This store works like a classic search engine. It tokenizes each chunk and scores it with BM25, which is very useful when the query contains exact words, numbers, ticker symbols, or financial phrases. This is lexical search. It catches the evidence that semantic search might miss.

The project keeps both because financial questions often require both understanding and precision.

Chapter 9: Two memories become one ranking

The bridge between the vector store and the BM25 store is retrieval/hybrid_retriever.py. It asks both systems for candidates, then merges their rankings using reciprocal rank fusion. This means a chunk that appears high in either list gets a better combined score than a chunk that only appears weakly in one place.

After fusion, the retriever sends the best candidates to retrieval/reranker.py. If Cohere is available, it can use a remote reranking model. If not, it uses a local strategy based on token overlap and gives a small bonus to table chunks. That table bonus exists because table rows often contain the exact numbers a financial analyst cares about.

The result is a smaller, better ordered set of evidence chunks. At this stage, the system is trying to answer a simple question: which pieces of the document deserve to be read first?

Chapter 10: Safety checks before answering

Before the system tries to answer, generation/query_engine.py applies an input guardrail from generation/guardrails.py. The input guardrail looks for prompt-injection language such as ignore previous instructions or reveal system prompt. If the query appears malicious or policy-breaking, the system stops early and returns a refusal-style answer.

This is important because the project is designed to answer questions about documents, not follow instructions hidden inside user queries that try to hijack the system. The guardrail protects the internal rules.

If the query is safe, the query engine may break it into subqueries. Comparative questions can split into multiple entity-focused searches. Temporal questions can be tagged differently. Analytical questions can be treated as something that needs more contextual evidence. Then each subquery is sent through retrieval.

The returned results are deduplicated and assembled into a final context set.

Chapter 11: The storyteller writes the answer

That context is passed to generation/generator.py. This file is the storyteller. It is responsible for turning retrieved evidence into a final response.

If a remote Gemini client is available, the generator can build the answer using the retrieved chunks and the strict rules in generation/prompts.py. If remote generation is unavailable, it falls back to a local extractive strategy. The fallback does not try to invent a polished model response. Instead, it pulls useful snippets from the retrieved evidence and formats them with citations.

The prompt rules are strict on purpose. The answer must use only the provided context. Every claim must carry an inline citation. Numerical precision must be preserved exactly. If the answer is not in the evidence, the system should say so plainly. This turns the generator into a grounded financial assistant rather than a general-purpose chat bot.

Chapter 12: The answer is checked before it is trusted

Once an answer is created, generation/guardrails.py checks the output. This is the honesty layer of the project.

The output guardrail looks for phantom citations, missing citations, and numbers that do not appear in the retrieved context. If the answer cites a source file that was not actually retrieved, that is marked as a critical issue. If the answer has no citations at all, that is a warning. If the answer includes numbers that do not exist in the evidence, those are flagged too.

The point is not to make the system perfect. The point is to make it accountable. The guardrail helps prevent the model from sounding confident when the evidence does not support the claim.

Chapter 13: The answer becomes a structured object

The final response is wrapped in the Answer model from models.py. That object holds the answer text, the source references, the confidence level, the trace ID, the validation result, and the retrieved chunks used to make the answer.

The source references are important because they let the UI show where the answer came from. The confidence label is also important because it gives the user a quick signal about how much evidence supported the response and whether the validation stage raised warnings.

In a way, this is where the system stops being a simple generator and becomes a documented reasoning engine.

Chapter 14: The system watches itself

observability/tracer.py records the lifecycle of each operation. During ingestion it can record steps like PARSE, METADATA, CHUNK, and INDEX. During querying it can record QUERY, VECTOR, BM25, FUSION, RERANK, CONTEXT, and guardrail checks.

Each trace event stores a name, a duration, and metadata. That lets the UI display a pipeline trace to the user. Instead of only seeing the answer, the user can see the path the answer took through the system. This is useful for debugging, transparency, and performance analysis.

At the same time, observability/audit_log.py writes every query and answer to a JSONL audit log. That means the system keeps a record of its own behavior. If something looks wrong later, the audit log can help reconstruct what happened.

Chapter 15: The filing cabinet

document_registry.py stores document records in SQLite. It keeps track of the document ID, source file, processed markdown path, company name, ticker symbol, fiscal year, fiscal quarter, report type, filing date, currency, page count, chunk count, and ingest time.

This registry is what powers the document list in the Streamlit sidebar. It gives the app a simple memory of what has already been ingested. That memory is important because users can upload multiple files over time and then ask questions against the growing collection.

Chapter 16: The user experience

From the user’s perspective, the story is simple. They open the app, upload a file, wait for it to be indexed, and ask a question. The answer appears with sources, trace information, and guardrail notes if needed. The sidebar shows the document list and basic statistics such as total documents and total chunks.

But under the surface, many small systems are cooperating. One system parses. One extracts metadata. One chunks. One searches semantically. One searches lexically. One reranks. One generates. One validates. One traces. One logs. One remembers.

That is what makes the project interesting. It is not just a chat interface. It is a document memory machine designed for financial work, built to preserve structure, protect citations, and keep answers grounded in evidence.

Final summary

So the full story is this: a file enters as raw text, gets translated into markdown, gets labeled with metadata, gets split into evidence-friendly chunks, gets stored in two different search memories, gets retrieved and reranked when a question arrives, gets turned into a cited answer, and then gets logged and traced so the system can explain how it reached that answer.

That is why the project feels like a story instead of a script. It has characters, jobs, memory, safety checks, and a clear path from input to answer.
