# Bugs

Bugs worth remembering: what went wrong, why, and which test stops it coming back.

## Visitors could get answers from each other's papers
Fixed in [#9](https://github.com/Ali-Rafiaei/rag-research-assistant/pull/9).

- **Symptom:** when two people used the app at the same time, one person's search could return chunks from the other's papers.
- **Cause:** all in-memory Chroma stores in one process share a database, and LangChain names every collection `langchain` unless told otherwise. Each visitor had their own store object in `gr.State`, but every object pointed to the same collection.
- **Fix:** each upload creates a collection with a random name. It is deleted when the visitor uploads again, or by Gradio after they leave or two hours pass.
- **Test:** `tests/test_session_isolation.py` loads a different paper in each of two sessions, then searches one for the other's topic. It failed before the fix.
- **Why it was missed:** with one person testing, there is nobody else's data to see.
