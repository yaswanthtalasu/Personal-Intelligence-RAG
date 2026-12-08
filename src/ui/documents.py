"""Reusable Streamlit document upload, listing, and deletion component."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ui.backend_bridge import (
    DEFAULT_UPLOAD_DIR,
    delete_indexed_document,
    ingest_uploaded_files,
    list_indexed_documents,
    sanitize_error_message,
)


def render_document_manager(
    storage_path: str,
    collection_name: str,
    upload_dir: str = DEFAULT_UPLOAD_DIR,
) -> list[dict[str, Any]]:
    """Render file upload, ingestion progress, indexed document list, and deletion controls."""
    with st.expander("Document Management", expanded=False):
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            key="ui_doc_uploader",
        )

        if st.button(
            "Ingest Uploaded Files",
            key="btn_ingest_docs",
            disabled=not uploaded_files,
            use_container_width=True,
        ):
            progress_bar = st.progress(0.0, text="Starting ingestion...")

            def _on_progress(current: int, total: int, filename: str) -> None:
                fraction = current / max(1, total)
                progress_bar.progress(fraction, text=f"Processing {filename} ({current}/{total})...")

            results = ingest_uploaded_files(
                uploaded_files=uploaded_files or [],
                upload_dir=upload_dir,
                storage_path=storage_path,
                collection_name=collection_name,
                progress_callback=_on_progress,
            )
            progress_bar.empty()
            st.session_state["last_ingest_results"] = results

        last_results = st.session_state.get("last_ingest_results") or []
        for item in last_results:
            status = item.get("status")
            label = f"**{item.get('file_name')}**: {item.get('message')}"
            if status == "indexed":
                st.success(label)
            elif status == "skipped":
                st.info(label)
            else:
                st.error(label)

        try:
            docs = list_indexed_documents(
                storage_path=storage_path,
                collection_name=collection_name,
            )
        except Exception as exc:
            st.error(f"Could not read indexed documents: {sanitize_error_message(exc)}")
            return []

        st.markdown("---")
        st.caption(f"Indexed Documents ({len(docs)})")
        if not docs:
            st.info("No documents indexed yet.")
            return []

        for idx, doc in enumerate(docs):
            file_name = doc["file_name"]
            file_type = str(doc.get("file_type", "unknown")).upper()
            chunk_count = int(doc.get("chunk_count", 0))
            pages = doc.get("pages") or []
            file_hash = str(doc.get("file_hash") or "")[:8]

            page_info = (
                f"pages {pages[0]}–{pages[-1]}" if len(pages) > 1
                else (f"page {pages[0]}" if len(pages) == 1 else "no pages")
            )
            col_info, col_del = st.columns([4, 1])
            col_info.markdown(
                f"**{file_name}**  \n"
                f"`{file_type}` · {chunk_count} chunks · {page_info}"
                + (f" · `{file_hash}`" if file_hash else "")
            )
            if col_del.button(
                "🗑️",
                key=f"btn_delete_doc_{idx}_{file_name}",
                help=f"Remove '{file_name}' from vector store",
            ):
                try:
                    delete_indexed_document(
                        file_path=doc["file_path"],
                        storage_path=storage_path,
                        collection_name=collection_name,
                    )
                    st.session_state.pop("last_ingest_results", None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Delete failed: {sanitize_error_message(exc)}")

        return docs
