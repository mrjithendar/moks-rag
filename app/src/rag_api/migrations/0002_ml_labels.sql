-- Teacher labels (docs/ML.md "Models"): what an LLM said about a text, kept so that no text is labelled (and paid for)
-- twice. Only the text's sha256 is stored, never the text: the query log holds that, under its own retention.
-- kind: the model kind the label trains (router: the collection that answers a query, or "none"); teacher: the model
-- that gave it. Delete a kind's rows to have its texts labelled again (another teacher, another prompt).
create table rag_ml_labels (
    kind text not null,
    text_sha256 text not null,
    teacher text not null,
    label text not null,
    labeled_at timestamptz not null default now(),
    primary key (kind, text_sha256)
);
