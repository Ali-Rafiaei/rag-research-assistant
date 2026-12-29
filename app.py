try:
    import spaces
except ImportError:
    spaces = None
import os
import sys
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

# The Space runs this file without installing the package, so point Python at src/.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from paperqa.config import settings
from paperqa.generate import answer_with_citations, get_client
from paperqa.index import build_vectorstore, delete_vectorstore, get_embeddings
from paperqa.ingest import load_papers
from paperqa.log import log_request, log_time, setup_logging

if spaces is not None:

    @spaces.GPU
    def zerogpu_startup_probe():
        pass


@log_request("upload", expected=gr.Error)
def upload_papers(files, old_vectorstore, progress=gr.Progress()):
    if not files:
        delete_vectorstore(old_vectorstore)
        return (
            None,
            "Please select at least one PDF first.",
            gr.update(interactive=False),
            gr.update(interactive=False),
        )

    if len(files) > settings.max_files:
        raise gr.Error(
            f"You selected {len(files)} files. The limit is {settings.max_files}.",
            print_exception=False,
        )

    progress(0, desc="Loading and chunking papers...")
    paths = [f.name for f in files]
    with log_time("read") as details:
        try:
            chunks = load_papers(paths)
        except FileNotFoundError as error:
            raise gr.Error(
                "Your uploaded files have expired. Please select them again.",
                print_exception=False,
            ) from error
        details.update(files=len(paths), chunks=len(chunks))

    names = [os.path.basename(p) for p in paths]
    readable = {chunk.metadata["source_name"] for chunk in chunks}
    loaded = [name for name in names if name in readable]
    skipped = [name for name in names if name not in readable]
    if not loaded:
        raise gr.Error(
            f"No readable text found in {', '.join(skipped)}. This looks like a "
            "scanned PDF (page images without text), which isn't supported yet.",
            print_exception=False,  # Gradio would log the file names
        )

    progress(0.5, desc="Embedding and building vector store...")
    with log_time("index"):
        vectorstore = build_vectorstore(chunks)
    # Gradio doesn't run delete_callback when a state value is replaced. Deleting only
    # after the new store is built keeps the old papers usable if the upload fails.
    delete_vectorstore(old_vectorstore)

    status = f"Loaded {len(chunks)} chunks from {', '.join(loaded)}"
    if skipped:
        status += (
            f"\nSkipped {', '.join(skipped)}: no readable text found "
            "(probably a scanned PDF)."
        )
    return (
        vectorstore,
        status,
        gr.update(interactive=True),
        gr.update(interactive=True),
    )


@log_request("question", expected=gr.Error)
def ask_question(question, vectorstore):
    if vectorstore is None:
        return "Please upload papers first."
    return answer_with_citations(question, vectorstore)


with gr.Blocks(
    title="Research Paper Assistant",
    # Gradio keeps uploaded PDFs on disk. Every 10 minutes, delete those that are
    # older than the session limit.
    delete_cache=(600, settings.session_ttl_seconds),
) as demo:
    gr.Markdown("# Research Paper Assistant")
    gr.Markdown(
        "Upload one or more research papers (PDFs), then ask questions across all of them. "
        f"Up to {settings.max_files} files, {settings.max_file_mb} MB each."
    )

    vectorstore_state = gr.State(
        None,
        time_to_live=settings.session_ttl_seconds,
        delete_callback=delete_vectorstore,
    )

    with gr.Group():
        files = gr.File(
            label="Upload Papers", file_types=[".pdf"], file_count="multiple"
        )
        with gr.Row():
            # empty spacer, absorbs the row's leftover width, pushing the button right
            gr.Markdown("")
            upload_btn = gr.Button(
                "Load Papers", variant="primary", scale=0, interactive=False
            )

    status = gr.Textbox(label="Status", interactive=False)

    question = gr.Textbox(
        label="Ask a Question",
        placeholder="How do the methods in these papers differ?",
        lines=2,
        interactive=False,
    )
    ask_btn = gr.Button("Ask", variant="primary", interactive=False)

    upload_btn.click(
        upload_papers,
        inputs=[files, vectorstore_state],
        outputs=[vectorstore_state, status, question, ask_btn],
    )

    files.change(
        lambda selected: gr.update(interactive=bool(selected)),
        inputs=files,
        outputs=upload_btn,
    )

    answer = gr.Textbox(label="Answer with citations:", lines=10)

    ask_btn.click(ask_question, inputs=[question, vectorstore_state], outputs=answer)
    question.submit(ask_question, inputs=[question, vectorstore_state], outputs=answer)

if __name__ == "__main__":
    load_dotenv()
    setup_logging()
    # Start both now: a missing key fails at startup, and no visitor waits for the model.
    get_client()
    get_embeddings()
    demo.launch(max_file_size=f"{settings.max_file_mb}mb")
