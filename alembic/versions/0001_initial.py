"""Initial schema: documents, pages, chunks (pgvector + tsvector), questions, ingestion jobs.

Revision ID: 0001
Revises:
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE documents (
            id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            doc_id          text NOT NULL UNIQUE,
            kind            text NOT NULL,
            exam            text NOT NULL,
            year            int,
            session         int,
            shift           int,
            paper           int,
            exam_date       date,
            language        text NOT NULL DEFAULT 'en',
            subject         text,
            class_level     int,
            book_title      text,
            book_code       text,
            part            int,
            chapter_number  int,
            chapter_title   text,
            source_url      text NOT NULL,
            s3_key          text NOT NULL UNIQUE,
            sha256          char(64) NOT NULL,
            size_bytes      bigint NOT NULL,
            page_count      int,
            license         text NOT NULL,
            status          text NOT NULL DEFAULT 'registered',
            error           text,
            ingested_sha256 char(64),
            created_at      timestamptz NOT NULL DEFAULT now(),
            updated_at      timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX documents_filter_idx ON documents (exam, subject, class_level, year)")

    op.execute(
        """
        CREATE TABLE pages (
            document_id   uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page_number   int NOT NULL,
            page_label    text,
            text          text NOT NULL,
            char_count    int NOT NULL,
            image_s3_key  text,
            PRIMARY KEY (document_id, page_number)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE chunks (
            id            bigserial PRIMARY KEY,
            document_id   uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            ordinal       int NOT NULL,
            kind          text NOT NULL,
            section_path  text[] NOT NULL DEFAULT '{}',
            heading       text,
            page_start    int NOT NULL,
            page_end      int NOT NULL,
            page_label_start text,
            page_label_end   text,
            content       text NOT NULL,
            embedding     vector(768),
            tsv           tsvector GENERATED ALWAYS AS (
                setweight(to_tsvector('english', coalesce(heading, '')), 'A')
                || setweight(to_tsvector('english', content), 'B')
            ) STORED,
            UNIQUE (document_id, ordinal)
        )
        """
    )
    op.execute("CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv)")
    op.execute("CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)")

    op.execute(
        """
        CREATE TABLE questions (
            id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            document_id     uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            exam            text NOT NULL,
            year            int NOT NULL,
            paper           int,
            session         int,
            shift           int,
            exam_date       date,
            number          int NOT NULL,
            external_id     text,
            subject         text NOT NULL,
            section         text,
            qtype           text NOT NULL,
            marks_correct   numeric NOT NULL,
            marks_wrong     numeric NOT NULL,
            partial_marking boolean NOT NULL DEFAULT false,
            text            text NOT NULL DEFAULT '',
            options         jsonb NOT NULL DEFAULT '[]',
            answer          jsonb,
            answer_source   text,
            page_numbers    int[] NOT NULL DEFAULT '{}',
            image_s3_keys   text[] NOT NULL DEFAULT '{}',
            needs_vision    boolean NOT NULL DEFAULT false,
            metadata        jsonb NOT NULL DEFAULT '{}',
            UNIQUE (document_id, subject, number)
        )
        """
    )
    op.execute("CREATE INDEX questions_filter_idx ON questions (exam, year, subject, qtype)")

    op.execute(
        """
        CREATE TABLE ingestion_jobs (
            id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            document_id  uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            queue_job_id text,
            status       text NOT NULL DEFAULT 'queued',
            stats        jsonb NOT NULL DEFAULT '{}',
            error        text,
            created_at   timestamptz NOT NULL DEFAULT now(),
            started_at   timestamptz,
            finished_at  timestamptz
        )
        """
    )
    op.execute("CREATE INDEX ingestion_jobs_doc_idx ON ingestion_jobs (document_id, created_at DESC)")


def downgrade() -> None:
    for table in ("ingestion_jobs", "questions", "chunks", "pages", "documents"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
